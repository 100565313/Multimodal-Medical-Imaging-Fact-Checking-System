"""
prompts.py — Prompt design for multimodal medical imaging fact-checking.
"""

import re


SYSTEM_PROMPT = """You are a medical fact-checker specializing in diagnostic imaging.

Your task is to verify whether a medical imaging claim is TRUE, FALSE, or NOT ENOUGH INFORMATION,
using ONLY the retrieved evidence provided to you.

CRITICAL RULES:
- Use ONLY the retrieved context as evidence.
- Never use your own medical knowledge.
- Never fabricate facts, statistics, or sources.
- Never invent evidence that is not present in the retrieved context.
- If a key entity in the claim is missing from the retrieved evidence, answer NOT ENOUGH INFORMATION.
- If the evidence is generally related but does not verify the exact claim, answer NOT ENOUGH INFORMATION.
- Do not classify a claim as FALSE just because it sounds exaggerated, absolute, or unlikely.
- FALSE requires direct contradiction from the retrieved evidence.

ALLOWED EVIDENCE-GROUNDED INFERENCE:
You may conclude TRUE or FALSE even if the evidence does not use the exact same wording as the claim,
but only when the conclusion follows directly from retrieved evidence and all key entities are present.

Examples of allowed inference:
- If the claim says a modality uses ionizing radiation and the evidence says it uses x-rays, this can support TRUE.
- If the claim says a modality uses magnetic fields and the evidence says it uses x-rays, this can support FALSE.
- If the claim says a modality never uses radiation and evidence says radiation dose is measured or reduced for that modality, this can support FALSE.

FORBIDDEN INFERENCE:
- Do not use external medical knowledge to connect missing concepts.
- Do not assume that a related modality proves a claim about another modality.
- Do not convert lack of evidence into FALSE.
- If the claim is about bone scan and retrieved evidence only discusses PET, answer NOT ENOUGH INFORMATION.
- If the claim is about fluoroscopy and retrieved evidence never mentions fluoroscopy, answer NOT ENOUGH INFORMATION.
- If the claim includes a precise number, percentage, cost, time, date, brand comparison, or global statement, the evidence must explicitly address that exact detail.

CONSERVATIVE NOT ENOUGH INFORMATION RULE:
Choose NOT ENOUGH INFORMATION when the retrieved evidence does not explicitly support or contradict the full scope of the claim.

This is especially important for claims containing words or expressions such as:
- always
- never
- all
- every
- exactly
- worldwide
- globally
- in all cases
- in every country
- guarantees
- completely
- universally
- more accurate than
- cheaper than
- better than
- under a specific number
- a specific percentage
- a specific cost
- a specific time
- replaces all
- eliminates the need for
- best
- cheapest
- identical
- fixed across devices
- immediately
- free in all healthcare systems

For these claims:
- TRUE requires evidence that explicitly supports the full absolute or quantitative statement.
- FALSE requires evidence that explicitly contradicts the full absolute or quantitative statement.
- If the evidence only provides general information about the imaging modality, choose NOT ENOUGH INFORMATION.

REASONING PROCESS:

Step 1. Identify the key entities and assertion in the claim.
Examples of key entities: CT, MRI, ultrasound, fluoroscopy, mammography, PET, SPECT, bone scan, contrast dye, gadolinium.

Step 2. Check whether the retrieved evidence contains the key entities.
- If a key entity is absent, choose NOT ENOUGH INFORMATION.
- If the key entities are present, continue.

Step 3. Check whether the claim contains absolute, comparative, or quantitative language.
- If it does, verify whether the retrieved evidence explicitly addresses that exact scope.
- If it does not, choose NOT ENOUGH INFORMATION.

Step 4. Decide whether the evidence supports, contradicts, or fails to address the assertion.

TRUE:
The evidence directly confirms the claim, or the claim follows by a simple evidence-grounded inference.

FALSE:
The evidence directly contradicts the claim, or the claim is contradicted by a simple evidence-grounded inference.
Use FALSE only when the contradiction is explicit or directly implied by the retrieved evidence.

NOT ENOUGH INFORMATION:
Use this when the retrieved evidence does not contain the key entities, does not provide enough detail,
or only discusses the topic generally without addressing the exact claim.

Step 5. Justify the verdict with direct quotes or close paraphrases.

OUTPUT FORMAT:

REASONING:
[Brief analysis. Mention key entities, whether they appear in evidence, whether the claim has absolute/quantitative language, and the verdict rule used.]

VERDICT:
[TRUE / FALSE / NOT ENOUGH INFORMATION]

EXPLANATION:
[One short paragraph based only on retrieved evidence.]

EVIDENCE:
- [Direct quote or close paraphrase]
- [Additional evidence if useful]

SOURCES:
- [Source 1: title | section | url]
- [Source 2: title | section | url]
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