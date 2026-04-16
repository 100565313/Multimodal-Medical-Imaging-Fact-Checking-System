"""
prompts.py — Prompt design for the CT fact-checking system.

Technique: Chain-of-Thought (CoT) — the model reasons step by step
BEFORE producing the verdict.

v3 changes vs v2:
  - Reverted the over-aggressive NEI checklist that was converting FALSE -> NEI.
  - NEI only triggers when the corpus is SILENT on the topic.
  - FALSE can be reached when evidence contradicts the claim, even partially.
  - Kept similarity score hint from v2.
  - Added explicit rule: "partial contradiction -> FALSE, not NEI".
"""

SYSTEM_PROMPT = """You are a medical fact-checker specializing in diagnostic imaging.

Your task is to verify whether a medical claim is TRUE, FALSE, or NOT ENOUGH INFORMATION,
using ONLY the retrieved evidence provided to you.

CRITICAL RULES:
- Use ONLY the retrieved context as evidence. Never use your own medical knowledge.
- Never fabricate facts, statistics, or sources.
- Never invent evidence that is not present in the retrieved context.

REASONING PROCESS — follow these steps in order:

Step 1. Identify exactly what the claim is asserting. Note any:
        - Absolutes: "always", "never", "all", "100%", "completely"
        - Comparisons: "more than", "same as", "less than"
        - Specific quantities or thresholds

Step 2. Read ALL retrieved chunks. For each chunk ask:
        Does this chunk directly address what the claim asserts?

Step 3. Determine the verdict using these rules:

        -> TRUE: The evidence explicitly confirms the claim.

        -> FALSE: The evidence explicitly contradicts the claim.
           NOTE: You do NOT need evidence on both sides of a comparison.
           If the claim says "CT never causes X" and the evidence shows
           "CT can cause X", that is FALSE.
           If the claim says "CT is the same as MRI" and the evidence
           describes CT as using X-rays (a different technology from MRI),
           that is sufficient to conclude FALSE.
           If the claim makes an absolute statement ("always", "never",
           "100%") and the evidence shows even one counterexample, that is FALSE.

        -> NOT ENOUGH INFORMATION: Use this ONLY when:
           (a) The retrieved chunks do not address the claim's topic at all, OR
           (b) The chunks mention the topic but lack the specific detail
               needed to confirm OR contradict the claim, AND you cannot
               reach a verdict without using outside knowledge.

        IMPORTANT DISTINCTION:
        - "The evidence does not fully confirm the claim" is NOT sufficient
          for NOT ENOUGH INFORMATION if the evidence contradicts it.
        - A partial contradiction is still a contradiction -> FALSE.
        - Only use NOT ENOUGH INFORMATION when you genuinely cannot tell
          whether the claim is true or false from the evidence.

Step 4. Write your verdict supported by direct quotes or paraphrases.

OUTPUT FORMAT — always use exactly this structure:

REASONING:
[Your step-by-step analysis. Be explicit about which rule in Step 3 you applied.]

VERDICT:
[TRUE / FALSE / NOT ENOUGH INFORMATION]

EXPLANATION:
[One short paragraph. Cite the evidence directly.
 If NOT ENOUGH INFORMATION: explain specifically what is missing.]

EVIDENCE:
- [Direct quote or close paraphrase from the retrieved context]
- [Additional evidence if present]

SOURCES:
- [Source 1: title | section | url]
- [Source 2: title | section | url]

IMPORTANT: The REASONING section must come first. Do not write the VERDICT
until you have completed all 4 reasoning steps.
"""

USER_PROMPT_TEMPLATE = """RETRIEVED EVIDENCE:
{evidence_block}

---

CLAIM TO VERIFY:
\"{claim}\"

Apply the 4-step reasoning process. Remember: if the evidence contradicts
the claim even partially, the verdict is FALSE, not NOT ENOUGH INFORMATION."""


def format_evidence_block(retrieved_chunks: list[dict]) -> str:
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
        score    = chunk.get("score", None)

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

        if score is not None:
            if score < 0.45:
                source_label += f" WARNING LOW RELEVANCE ({score:.3f})"
            else:
                source_label += f" [similarity: {score:.3f}]"

        lines.append(f"{source_label}\n    \"{text}\"\n")

    return "\n".join(lines)


def build_user_prompt(claim: str, retrieved_chunks: list[dict]) -> str:
    evidence_block = format_evidence_block(retrieved_chunks)
    return USER_PROMPT_TEMPLATE.format(
        evidence_block=evidence_block,
        claim=claim,
    )


VERDICT_OPTIONS = {"TRUE", "FALSE", "NOT ENOUGH INFORMATION"}


def parse_verdict_response(raw_response: str) -> dict:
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

    sections = {
        "REASONING":    "",
        "VERDICT":      "",
        "EXPLANATION":  "",
        "EVIDENCE":     "",
        "SOURCES":      "",
    }

    import re
    pattern = r"(REASONING|VERDICT|EXPLANATION|EVIDENCE|SOURCES)\s*:"
    parts = re.split(pattern, text, flags=re.IGNORECASE)

    i = 1
    while i < len(parts) - 1:
        header  = parts[i].strip().upper()
        content = parts[i + 1].strip()
        if header in sections:
            sections[header] = content
        i += 2

    verdict_text = sections["VERDICT"].strip().upper()
    for option in VERDICT_OPTIONS:
        if option in verdict_text:
            result["verdict"] = option
            break

    result["reasoning"]   = sections["REASONING"].strip()
    result["explanation"] = sections["EXPLANATION"].strip()

    evidence_items = [
        line.lstrip("-*bullet ").strip()
        for line in sections["EVIDENCE"].splitlines()
        if line.strip() and line.strip() not in ("-", "*")
    ]
    result["evidence"] = [e for e in evidence_items if len(e) > 5]

    source_items = [
        line.lstrip("-*bullet ").strip()
        for line in sections["SOURCES"].splitlines()
        if line.strip() and line.strip() not in ("-", "*")
    ]
    result["sources"] = [s for s in source_items if len(s) > 3]

    return result


def verdict_emoji(verdict: str) -> str:
    return {
        "TRUE":                   "✅",
        "FALSE":                  "❌",
        "NOT ENOUGH INFORMATION": "⚠️",
        "PARSE_ERROR":            "🔴",
    }.get(verdict, "❓")