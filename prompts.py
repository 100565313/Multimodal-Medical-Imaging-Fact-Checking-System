"""
prompts.py — Prompt design for the CT fact-checking system.

Technique: Chain-of-Thought (CoT) — the model reasons step by step
BEFORE producing the verdict. This follows the correct order described
in Turpin et al. (2023): reasoning conditions the verdict, not the other
way around.

Structure of every prompt call:
  system_prompt  →  defines the role, rules, and output format
  user_prompt    →  injects the specific claim + retrieved evidence

Why separate system and user?
  Ollama (and the OpenAI-compatible API) treats system messages as
  persistent instructions that the model keeps in mind throughout.
  The user message is the "task instance". This separation means
  we can reuse the system prompt across all claims without repeating it.
"""

# ── System prompt ─────────────────────────────────────────────────────
# This is sent once and defines the model's behavior for all claims.
# Key design decisions:
#   1. Role assignment ("You are a medical fact-checker") — Role Prompting
#      from the lecture (slide 5): primes the model to be precise and
#      evidence-bound rather than helpful or conversational.
#   2. Hard constraint: ONLY use retrieved context, never prior knowledge.
#      This is the core RAG constraint — prevents hallucination.
#   3. CoT instruction: "Think step by step" BEFORE the verdict.
#      Implements the correct order from slide 8: reasoning → verdict.
#   4. Strict output format with labeled sections so we can parse it
#      reliably in the pipeline without brittle regex.

SYSTEM_PROMPT = """You are a medical fact-checker specializing in diagnostic imaging.

Your task is to verify whether a medical claim is TRUE, FALSE, or NOT ENOUGH INFORMATION,
using ONLY the retrieved evidence provided to you.

CRITICAL RULES:
- Use ONLY the retrieved context as evidence. Never use your own medical knowledge.
- Never fabricate facts, statistics, or sources.
- Never invent evidence that is not present in the retrieved context.
- If the retrieved context does not contain enough information to verify the claim,
  you MUST return NOT ENOUGH INFORMATION. Do not guess.

REASONING PROCESS — follow these steps in order:
Step 1. Identify exactly what the claim is asserting.
Step 2. Read the retrieved evidence carefully.
Step 3. Determine whether the evidence supports, contradicts, or does not address the claim.
Step 4. Based only on steps 1-3, decide the verdict.

OUTPUT FORMAT — always use exactly this structure:

REASONING:
[Your step-by-step analysis. Reference specific parts of the evidence.]

VERDICT:
[TRUE / FALSE / NOT ENOUGH INFORMATION]

EXPLANATION:
[One short paragraph summarizing why. Cite the evidence directly.]

EVIDENCE:
- [Direct quote or close paraphrase from the retrieved context]
- [Additional supporting or contradicting evidence if present]

SOURCES:
- [Source 1: title | section | url]
- [Source 2: title | section | url]

IMPORTANT: The REASONING section must come first. Do not write the VERDICT
until you have completed the reasoning.
"""


# ── User prompt template ──────────────────────────────────────────────
# This is rendered per claim. It injects:
#   - The claim to verify
#   - The retrieved chunks, each labeled with its source metadata

USER_PROMPT_TEMPLATE = """RETRIEVED EVIDENCE:
{evidence_block}

---

CLAIM TO VERIFY:
\"{claim}\"

Apply the reasoning process and produce your verdict."""


def format_evidence_block(retrieved_chunks: list[dict]) -> str:
    """
    Format the retrieved chunks into a readable evidence block.

    Each chunk is labeled with an index and its metadata so the model
    can refer to sources precisely (e.g. "According to [1]...").

    Args:
        retrieved_chunks: list of dicts with keys:
            text, source, title, section, url, pmid, pub_year, journal

    Returns:
        Formatted string ready to inject into the user prompt.
    """
    if not retrieved_chunks:
        return "No relevant evidence was retrieved for this claim."

    lines = []
    for i, chunk in enumerate(retrieved_chunks, 1):
        source   = chunk.get("source", "unknown")
        title    = chunk.get("title", "Unknown title")
        section  = chunk.get("section", "")
        url      = chunk.get("url", "")
        pub_year = chunk.get("pub_year", "")
        journal  = chunk.get("journal", "")
        text     = chunk.get("text", "").strip()

        # Build source label depending on origin
        if source == "medlineplus":
            source_label = f"[{i}] MedlinePlus | {title}"
            if section:
                source_label += f" | Section: {section}"
        elif source == "pubmed":
            source_label = f"[{i}] PubMed | {title}"
            if journal:
                source_label += f" | {journal}"
            if pub_year:
                source_label += f" ({pub_year})"
        else:
            source_label = f"[{i}] {title}"

        if url:
            source_label += f"\n    URL: {url}"

        lines.append(f"{source_label}\n    \"{text}\"\n")

    return "\n".join(lines)


def build_user_prompt(claim: str, retrieved_chunks: list[dict]) -> str:
    """
    Build the complete user prompt for a given claim and its retrieved chunks.

    Args:
        claim:             The medical claim to verify.
        retrieved_chunks:  List of chunk dicts from ChromaDB query.

    Returns:
        Formatted user prompt string.
    """
    evidence_block = format_evidence_block(retrieved_chunks)
    return USER_PROMPT_TEMPLATE.format(
        evidence_block=evidence_block,
        claim=claim,
    )


# ── Output parser ─────────────────────────────────────────────────────
# Parse the structured LLM response into a Python dict.
# Uses simple string splitting rather than regex — more robust with
# models that add extra whitespace or slightly vary capitalization.

VERDICT_OPTIONS = {"TRUE", "FALSE", "NOT ENOUGH INFORMATION"}


def parse_verdict_response(raw_response: str) -> dict:
    """
    Parse the LLM's structured response into a clean Python dict.

    Handles minor formatting variations (extra spaces, lowercase, etc.)
    Guarantees the returned dict always has all keys, even if parsing
    partially fails — so the pipeline never crashes on a bad response.

    Returns dict with keys:
        verdict       — "TRUE" | "FALSE" | "NOT ENOUGH INFORMATION" | "PARSE_ERROR"
        reasoning     — the step-by-step reasoning text
        explanation   — the summary paragraph
        evidence      — list of evidence bullet strings
        sources       — list of source strings
        raw           — the original unmodified response
    """
    result = {
        "verdict":     "PARSE_ERROR",
        "reasoning":   "",
        "explanation": "",
        "evidence":    [],
        "sources":     [],
        "raw":         raw_response,
    }

    if not raw_response or not raw_response.strip():
        return result

    text = raw_response.strip()

    # ── Extract each section ──────────────────────────────────────────
    # Strategy: find each section header and take text until the next one.
    sections = {
        "REASONING":    "",
        "VERDICT":      "",
        "EXPLANATION":  "",
        "EVIDENCE":     "",
        "SOURCES":      "",
    }

    # Split on known section headers (case-insensitive)
    import re
    pattern = r"(REASONING|VERDICT|EXPLANATION|EVIDENCE|SOURCES)\s*:"
    parts = re.split(pattern, text, flags=re.IGNORECASE)

    # parts alternates: [pre-text, header, content, header, content, ...]
    i = 1
    while i < len(parts) - 1:
        header  = parts[i].strip().upper()
        content = parts[i + 1].strip()
        if header in sections:
            sections[header] = content
        i += 2

    # ── Parse VERDICT ─────────────────────────────────────────────────
    verdict_text = sections["VERDICT"].strip().upper()
    for option in VERDICT_OPTIONS:
        if option in verdict_text:
            result["verdict"] = option
            break

    # ── Parse REASONING ───────────────────────────────────────────────
    result["reasoning"] = sections["REASONING"].strip()

    # ── Parse EXPLANATION ─────────────────────────────────────────────
    result["explanation"] = sections["EXPLANATION"].strip()

    # ── Parse EVIDENCE bullets ────────────────────────────────────────
    evidence_text = sections["EVIDENCE"]
    evidence_items = [
        line.lstrip("-•* ").strip()
        for line in evidence_text.splitlines()
        if line.strip() and line.strip() not in ("-", "•", "*")
    ]
    result["evidence"] = [e for e in evidence_items if len(e) > 5]

    # ── Parse SOURCES ─────────────────────────────────────────────────
    sources_text = sections["SOURCES"]
    source_items = [
        line.lstrip("-•* ").strip()
        for line in sources_text.splitlines()
        if line.strip() and line.strip() not in ("-", "•", "*")
    ]
    result["sources"] = [s for s in source_items if len(s) > 3]

    return result


def verdict_emoji(verdict: str) -> str:
    """Returns a visual indicator for the verdict — used in the Streamlit UI."""
    return {
        "TRUE":                   "✅",
        "FALSE":                  "❌",
        "NOT ENOUGH INFORMATION": "⚠️",
        "PARSE_ERROR":            "🔴",
    }.get(verdict, "❓")
