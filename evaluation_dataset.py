"""
evaluation_dataset.py — Ground-truth dataset for RAG fact-checking evaluation.

40 claims about CT and medical imaging diagnostics.
Labels based on MedlinePlus and PubMed content (the actual corpus sources).

Distribution:
  TRUE                   : 16 claims  (40%)
  FALSE                  : 16 claims  (40%)
  NOT ENOUGH INFORMATION :  8 claims  (20%)

Usage:
    from evaluation_dataset import EVALUATION_CLAIMS
    for item in EVALUATION_CLAIMS:
        claim      = item["claim"]
        expected   = item["expected_verdict"]   # "TRUE" | "FALSE" | "NOT ENOUGH INFORMATION"
        difficulty = item["difficulty"]         # "easy" | "medium" | "hard"
        category   = item["category"]
        notes      = item["notes"]
"""

EVALUATION_CLAIMS = [

    # ══════════════════════════════════════════════════════════════════
    # TRUE — clearly supported by MedlinePlus / PubMed CT articles
    # ══════════════════════════════════════════════════════════════════

    {
        "claim": "CT scans use ionizing radiation to produce images of the body.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "CT basics",
        "notes": "Core fact in every MedlinePlus CT article.",
    },
    {
        "claim": "Patients are usually asked to lie still on a table that slides into the CT scanner.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "CT procedure",
        "notes": "Standard procedure description on MedlinePlus.",
    },
    {
        "claim": "A CT scan of the chest can be used to detect lung cancer.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "CT clinical use",
        "notes": "Covered in lung cancer and chest CT articles on MedlinePlus.",
    },
    {
        "claim": "Low-dose CT of the lungs is recommended as a screening tool for lung cancer in high-risk individuals.",
        "expected_verdict": "TRUE",
        "difficulty": "medium",
        "category": "CT screening",
        "notes": "MedlinePlus article 007369 covers low-dose CT lung screening.",
    },
    {
        "claim": "Contrast dye may be injected intravenously before a CT scan to improve visibility of certain structures.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "CT contrast",
        "notes": "Standard MedlinePlus content on CT with contrast.",
    },
    {
        "claim": "CT scans produce cross-sectional images of the body.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "CT basics",
        "notes": "Fundamental definition of CT imaging.",
    },
    {
        "claim": "Patients with kidney problems may need special precautions before receiving contrast dye for a CT scan.",
        "expected_verdict": "TRUE",
        "difficulty": "medium",
        "category": "CT contrast",
        "notes": "Contrast nephropathy article on MedlinePlus.",
    },
    {
        "claim": "A CT scan can help diagnose appendicitis.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "CT clinical use",
        "notes": "Covered in MedlinePlus appendicitis and abdominal CT articles.",
    },
    {
        "claim": "CT angiography can visualize blood vessels without traditional invasive catheterization.",
        "expected_verdict": "TRUE",
        "difficulty": "medium",
        "category": "CT angiography",
        "notes": "MedlinePlus CT angiography articles.",
    },
    {
        "claim": "Head CT scans are commonly used to evaluate patients after a head injury.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "CT clinical use",
        "notes": "Standard use case described in head CT MedlinePlus article.",
    },
    {
        "claim": "CT scans expose patients to higher radiation doses than standard X-rays.",
        "expected_verdict": "TRUE",
        "difficulty": "medium",
        "category": "CT radiation",
        "notes": "Covered in radiation exposure and CT safety articles.",
    },
    {
        "claim": "A CT scan can detect kidney stones.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "CT clinical use",
        "notes": "Kidney stones article and CT urography on MedlinePlus.",
    },
    {
        "claim": "Patients may be asked to avoid eating or drinking for several hours before a CT scan with contrast.",
        "expected_verdict": "TRUE",
        "difficulty": "medium",
        "category": "CT preparation",
        "notes": "Standard preparation instructions on MedlinePlus.",
    },
    {
        "claim": "CT scans can show the size, shape, and position of internal organs.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "CT basics",
        "notes": "General CT description on MedlinePlus.",
    },
    {
        "claim": "Pulmonary embolism can be diagnosed using CT pulmonary angiography.",
        "expected_verdict": "TRUE",
        "difficulty": "medium",
        "category": "CT clinical use",
        "notes": "Pulmonary embolism and CT angiography articles on MedlinePlus.",
    },
    {
        "claim": "Metal objects such as jewelry should be removed before a CT scan.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "CT preparation",
        "notes": "Standard preparation instructions.",
    },

    # ══════════════════════════════════════════════════════════════════
    # FALSE — contradicted by MedlinePlus / PubMed CT articles
    # ══════════════════════════════════════════════════════════════════

    {
        "claim": "CT scans do not use any form of radiation.",
        "expected_verdict": "FALSE",
        "difficulty": "easy",
        "category": "CT basics",
        "notes": "Directly contradicts core CT definition.",
    },
    {
        "claim": "CT scans are completely safe for pregnant women with no risk to the fetus.",
        "expected_verdict": "FALSE",
        "difficulty": "medium",
        "category": "CT radiation",
        "notes": "MedlinePlus consistently warns about radiation risk during pregnancy.",
    },
    {
        "claim": "A CT scan is the same procedure as an MRI scan.",
        "expected_verdict": "FALSE",
        "difficulty": "easy",
        "category": "CT vs other imaging",
        "notes": "CT uses X-rays; MRI uses magnetic fields. Distinct modalities.",
    },
    {
        "claim": "Contrast dye used in CT scans is always safe and never causes allergic reactions.",
        "expected_verdict": "FALSE",
        "difficulty": "medium",
        "category": "CT contrast",
        "notes": "MedlinePlus lists allergic reactions as a known risk of contrast.",
    },
    {
        "claim": "CT scans can diagnose all types of cancer with 100% accuracy.",
        "expected_verdict": "FALSE",
        "difficulty": "easy",
        "category": "CT clinical use",
        "notes": "No diagnostic tool has 100% accuracy; CT has known limitations.",
    },
    {
        "claim": "Low-dose CT exposes patients to more radiation than a standard CT scan.",
        "expected_verdict": "FALSE",
        "difficulty": "medium",
        "category": "CT radiation",
        "notes": "Low-dose CT is specifically designed to reduce radiation exposure.",
    },
    {
        "claim": "MRI scans use ionizing radiation just like CT scans.",
        "expected_verdict": "FALSE",
        "difficulty": "easy",
        "category": "CT vs other imaging",
        "notes": "MRI uses magnetic fields and radio waves, not ionizing radiation.",
    },
    {
        "claim": "Patients must be sedated for every CT scan procedure.",
        "expected_verdict": "FALSE",
        "difficulty": "easy",
        "category": "CT procedure",
        "notes": "Sedation is not routine; CT is typically quick and non-invasive.",
    },
    {
        "claim": "CT scans cannot detect bone fractures.",
        "expected_verdict": "FALSE",
        "difficulty": "easy",
        "category": "CT clinical use",
        "notes": "CT is highly effective for detecting complex fractures.",
    },
    {
        "claim": "Ultrasound uses ionizing radiation to generate images.",
        "expected_verdict": "FALSE",
        "difficulty": "easy",
        "category": "CT vs other imaging",
        "notes": "Ultrasound uses sound waves, not radiation.",
    },
    {
        "claim": "A CT scan of the abdomen cannot help diagnose diverticulitis.",
        "expected_verdict": "FALSE",
        "difficulty": "medium",
        "category": "CT clinical use",
        "notes": "Abdominal CT is a primary tool for diagnosing diverticulitis.",
    },
    {
        "claim": "Contrast dye for CT scans can only be administered orally.",
        "expected_verdict": "FALSE",
        "difficulty": "medium",
        "category": "CT contrast",
        "notes": "Contrast can be given IV, orally, or rectally depending on the scan.",
    },
    {
        "claim": "CT scans produce the same type of images as standard X-rays with no additional detail.",
        "expected_verdict": "FALSE",
        "difficulty": "medium",
        "category": "CT basics",
        "notes": "CT provides cross-sectional 3D detail far beyond plain X-rays.",
    },
    {
        "claim": "There is no radiation risk associated with repeated CT scans over a lifetime.",
        "expected_verdict": "FALSE",
        "difficulty": "medium",
        "category": "CT radiation",
        "notes": "Cumulative radiation exposure is a documented concern in MedlinePlus.",
    },
    {
        "claim": "CT scans are routinely used to monitor fetal development during pregnancy.",
        "expected_verdict": "FALSE",
        "difficulty": "medium",
        "category": "CT clinical use",
        "notes": "Ultrasound, not CT, is used for fetal monitoring due to radiation risk.",
    },
    {
        "claim": "A patient can move freely inside the CT scanner during image acquisition.",
        "expected_verdict": "FALSE",
        "difficulty": "easy",
        "category": "CT procedure",
        "notes": "Patients must remain still to avoid motion artifacts.",
    },

    # ══════════════════════════════════════════════════════════════════
    # NOT ENOUGH INFORMATION — topic outside corpus scope
    # ══════════════════════════════════════════════════════════════════

    {
        "claim": "CT scans are more cost-effective than MRI scans in all clinical scenarios.",
        "expected_verdict": "NOT ENOUGH INFORMATION",
        "difficulty": "hard",
        "category": "CT economics",
        "notes": "Cost-effectiveness comparisons are not covered in the MedlinePlus corpus.",
    },
    {
        "claim": "The global CT scanner market is expected to grow by 5% annually.",
        "expected_verdict": "NOT ENOUGH INFORMATION",
        "difficulty": "easy",
        "category": "CT market",
        "notes": "Market data is completely outside the scope of the medical corpus.",
    },
    {
        "claim": "Artificial intelligence algorithms can improve CT scan interpretation accuracy by more than 20%.",
        "expected_verdict": "NOT ENOUGH INFORMATION",
        "difficulty": "hard",
        "category": "CT AI",
        "notes": "AI-specific performance benchmarks are unlikely in the corpus.",
    },
    {
        "claim": "CT colonoscopy has the same patient preparation requirements as traditional colonoscopy.",
        "expected_verdict": "NOT ENOUGH INFORMATION",
        "difficulty": "hard",
        "category": "CT procedure",
        "notes": "Detailed comparison of prep protocols is not in the corpus.",
    },
    {
        "claim": "The specific wavelength of X-rays used in CT scanners affects image resolution in a quantifiable way.",
        "expected_verdict": "NOT ENOUGH INFORMATION",
        "difficulty": "hard",
        "category": "CT physics",
        "notes": "Technical physics of CT hardware is outside MedlinePlus scope.",
    },
    {
        "claim": "CT scans were first developed in the 1950s.",
        "expected_verdict": "NOT ENOUGH INFORMATION",
        "difficulty": "medium",
        "category": "CT history",
        "notes": "Historical development of CT technology is not in the corpus.",
    },
    {
        "claim": "The average radiologist reads more than 100 CT scans per day.",
        "expected_verdict": "NOT ENOUGH INFORMATION",
        "difficulty": "medium",
        "category": "CT workflow",
        "notes": "Radiologist workload statistics are not covered in the corpus.",
    },
    {
        "claim": "Photon-counting CT detectors produce significantly lower noise than conventional detectors.",
        "expected_verdict": "NOT ENOUGH INFORMATION",
        "difficulty": "hard",
        "category": "CT technology",
        "notes": "Photon-counting CT is a specialized hardware topic beyond MedlinePlus.",
    },
]


# ── Utility functions ─────────────────────────────────────────────────

def get_by_verdict(verdict: str) -> list[dict]:
    """Return all claims with a given expected verdict."""
    return [c for c in EVALUATION_CLAIMS if c["expected_verdict"] == verdict]


def get_by_difficulty(difficulty: str) -> list[dict]:
    """Return all claims with a given difficulty level."""
    return [c for c in EVALUATION_CLAIMS if c["difficulty"] == difficulty]


def print_summary():
    from collections import Counter
    verdicts    = Counter(c["expected_verdict"] for c in EVALUATION_CLAIMS)
    difficulties = Counter(c["difficulty"] for c in EVALUATION_CLAIMS)
    categories  = Counter(c["category"] for c in EVALUATION_CLAIMS)

    print(f"\n{'='*55}")
    print(f"  EVALUATION DATASET SUMMARY")
    print(f"{'='*55}")
    print(f"  Total claims: {len(EVALUATION_CLAIMS)}")
    print(f"\n  By verdict:")
    for v, n in verdicts.items():
        print(f"    {v:<30} {n:>3}")
    print(f"\n  By difficulty:")
    for d, n in difficulties.items():
        print(f"    {d:<10} {n:>3}")
    print(f"\n  By category:")
    for cat, n in sorted(categories.items(), key=lambda x: -x[1]):
        print(f"    {cat:<30} {n:>3}")
    print(f"{'='*55}\n")


if __name__ == "__main__":
    print_summary()
