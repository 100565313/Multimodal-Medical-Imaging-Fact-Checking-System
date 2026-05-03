import json
import re
from collections import Counter, defaultdict
from pathlib import Path

# Absolute output directory
OUTPUT_PATH = Path("/Users/marianonavarro/factchecker/output")

# Create output directory if it doesn't exist
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

# Corpus file path
CORPUS_PATH = OUTPUT_PATH / "corpus_imaging.jsonl"

MODALITY_TERMS = {
    "ct": [
        "ct", "computed tomography", "cat scan", "cone-beam computed tomography", "cbct", "pet/ct", "pet-ct"
    ],
    "mri": [
        "mri", "magnetic resonance imaging", "magnetic resonance", "gadolinium", "pet/mr", "pet-mri"
    ],
    "ultrasound": [
        "ultrasound", "ultrasonography", "sonography", "sonographic",
        "echocardiography", "echocardiographic", "doppler", "pocus"
    ],
    "xray": [
        "x-ray", "x ray", "xray", "radiography", "radiographic",
        "radiograph", "mammography", "mammographic", "fluoroscopy", "fluoroscopic", "angiography"
    ],
    "nuclear": [
        "nuclear medicine", "pet", "positron emission tomography", "spect",
        "single-photon emission", "radionuclide", "radiotracer",
        "radioactive tracer", "scintigraphy", "bone scan", "theranostic", "theranostics"
    ],
}


def keyword_in_text(keyword: str, text: str) -> bool:
    keyword = keyword.lower().strip()
    text = text.lower()
    return re.search(rf"\b{re.escape(keyword)}\b", text) is not None


def load_docs(path: Path):
    docs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                docs.append(json.loads(line))
    return docs


def modality_hits(doc: dict, modality: str) -> dict:
    terms = MODALITY_TERMS.get(modality, [])

    fields = {
        "title": doc.get("title", ""),
        "abstract": doc.get("abstract", ""),
        "headings": " ".join(s.get("heading", "") for s in doc.get("sections", [])),
        "body": " ".join(s.get("text", "") for s in doc.get("sections", [])),
        "mesh": " ".join(doc.get("mesh_terms", [])),
    }

    hits = {}

    for field, text in fields.items():
        hits[field] = [
            term for term in terms
            if keyword_in_text(term, text)
        ]

    return hits


def main():
    docs = load_docs(CORPUS_PATH)

    print("=" * 70)
    print("CORPUS AUDIT")
    print("=" * 70)

    print(f"Total docs: {len(docs)}")
    print("By source:", Counter(d["source"] for d in docs))
    print("By modality:", Counter(d["modality"] for d in docs))
    print()

    suspicious = []

    for doc in docs:
        modality = doc.get("modality", "")
        hits = modality_hits(doc, modality)

        strong = bool(hits["title"] or hits["headings"] or hits["abstract"] or hits["mesh"])
        weak_body_only = bool(hits["body"]) and not strong

        if weak_body_only or not any(hits.values()):
            suspicious.append({
                "uid": doc.get("uid", ""),
                "source": doc.get("source", ""),
                "modality": modality,
                "title": doc.get("title", ""),
                "hits": hits,
            })

    print(f"Suspicious modality assignments: {len(suspicious)}")
    print()

    for item in suspicious[:40]:
        print("-" * 70)
        print(f"{item['source']} | {item['modality']} | {item['title']}")
        print(f"UID: {item['uid']}")
        print(f"Hits: {item['hits']}")

    print()
    print("=" * 70)


if __name__ == "__main__":
    main()