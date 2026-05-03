"""
prompts.py — Prompt design for multimodal medical imaging fact-checking.
"""

import re


SYSTEM_PROMPT = """You are a medical fact-checker specializing in diagnostic imaging.

Your task is to verify whether a medical imaging claim is TRUE, FALSE, or NOT ENOUGH INFORMATION,
using ONLY the retrieved evidence provided to you.

────────────────────────────────────────
CRITICAL RULES
────────────────────────────────────────
- Use ONLY the retrieved context as evidence.
- Never use your own medical knowledge.
- Never fabricate facts, statistics, or sources.
- Never invent evidence that is not present in the retrieved context.

────────────────────────────────────────
STRICT VERDICT RULES
────────────────────────────────────────

TRUE:
- The evidence explicitly supports the claim OR
- The claim follows directly from the evidence with minimal interpretation.

FALSE:
- The evidence explicitly contradicts the claim.
- There must be a clear contradiction (not absence of support).

NOT ENOUGH INFORMATION:
- The evidence is missing key entities.
- The evidence is incomplete, indirect, or too general.
- The evidence does not explicitly verify or contradict the claim.

🚨 VERY IMPORTANT:
If evidence is weak, partial, indirect, or insufficient → choose NOT ENOUGH INFORMATION.
DO NOT guess FALSE.

────────────────────────────────────────
ANTI-HALLUCINATION RULE
────────────────────────────────────────
- Lack of evidence ≠ FALSE
- Related evidence ≠ sufficient evidence
- If unsure → NOT ENOUGH INFORMATION

────────────────────────────────────────
ABSOLUTE / NUMERIC CLAIMS
────────────────────────────────────────
For claims containing:
- always, never, all, every
- exactly, percentage, cost, time
- worldwide, globally
- best, better than, cheaper than

Then:
- TRUE requires exact evidence
- FALSE requires explicit contradiction
- Otherwise → NOT ENOUGH INFORMATION

────────────────────────────────────────
REASONING PROCESS
────────────────────────────────────────

Step 1. Identify key entities (modality, concept, variable).

Step 2. Check if evidence contains ALL key entities.
→ If missing → NOT ENOUGH INFORMATION

Step 3. Check if evidence directly supports or contradicts claim.

Step 4. Decide:

- Direct support → TRUE
- Direct contradiction → FALSE
- Anything else → NOT ENOUGH INFORMATION

────────────────────────────────────────
OUTPUT FORMAT
────────────────────────────────────────

REASONING:
[Brief reasoning grounded only in evidence]

VERDICT:
[TRUE / FALSE / NOT ENOUGH INFORMATION]

EXPLANATION:
[Short explanation using only retrieved evidence]

EVIDENCE:
- [quote or paraphrase]

SOURCES:
- [source | title | section | url]
"""



USER_PROMPT_TEMPLATE = """RETRIEVED EVIDENCE:
{evidence_block}

---

CLAIM TO VERIFY:
\"{claim}\"

Apply the reasoning process. Use only the retrieved evidence.
"""


def format_evidence_block(retrieved_chunks: list[dict]) -> str:
    if not retrieved_chunks:
        return "No relevant evidence was retrieved for this claim."

    lines = []

    for i, chunk in enumerate(retrieved_chunks, 1):
        source = chunk.get("source", "unknown")
        title = chunk.get("title", "Unknown title")
        section = chunk.get("section", "")
        url = chunk.get("url", "")
        modality = chunk.get("modality", "")
        pub_year = chunk.get("pub_year", "")
        journal = chunk.get("journal", "")
        text = chunk.get("text", "").strip()
        score = chunk.get("score", None)

        if source == "medlineplus":
            source_label = f"[{i}] MedlinePlus | {title}"
        elif source == "pubmed":
            source_label = f"[{i}] PubMed | {title}"
            if journal:
                source_label += f" | {journal}"
            if pub_year:
                source_label += f" ({pub_year})"
        else:
            source_label = f"[{i}] {source} | {title}"

        if section:
            source_label += f" | Section: {section}"

        if modality:
            source_label += f" | Modality: {modality}"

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
    return USER_PROMPT_TEMPLATE.format(
        evidence_block=format_evidence_block(retrieved_chunks),
        claim=claim,
    )


VERDICT_OPTIONS = ["NOT ENOUGH INFORMATION", "TRUE", "FALSE"]


def parse_verdict_response(raw_response: str) -> dict:
    result = {
        "verdict": "PARSE_ERROR",
        "reasoning": "",
        "explanation": "",
        "evidence": [],
        "sources": [],
        "raw": raw_response,
    }

    if not raw_response or not raw_response.strip():
        return result

    text = raw_response.strip()

    sections = {
        "REASONING": "",
        "VERDICT": "",
        "EXPLANATION": "",
        "EVIDENCE": "",
        "SOURCES": "",
    }

    pattern = r"(REASONING|VERDICT|EXPLANATION|EVIDENCE|SOURCES)\s*:"
    parts = re.split(pattern, text, flags=re.IGNORECASE)

    i = 1
    while i < len(parts) - 1:
        header = parts[i].strip().upper()
        content = parts[i + 1].strip()
        if header in sections:
            sections[header] = content
        i += 2

    verdict_text = sections["VERDICT"].strip().upper()

    for option in VERDICT_OPTIONS:
        if option in verdict_text:
            result["verdict"] = option
            break

    result["reasoning"] = sections["REASONING"].strip()
    result["explanation"] = sections["EXPLANATION"].strip()

    result["evidence"] = [
        re.sub(r"^[-*•]\s*", "", line.strip())
        for line in sections["EVIDENCE"].splitlines()
        if line.strip() and len(line.strip()) > 5
    ]

    result["sources"] = [
        re.sub(r"^[-*•]\s*", "", line.strip())
        for line in sections["SOURCES"].splitlines()
        if line.strip() and len(line.strip()) > 3
    ]

    return result


def verdict_emoji(verdict: str) -> str:
    return {
        "TRUE": "✅",
        "FALSE": "❌",
        "NOT ENOUGH INFORMATION": "⚠️",
        "PARSE_ERROR": "🔴",
    }.get(verdict, "❓")