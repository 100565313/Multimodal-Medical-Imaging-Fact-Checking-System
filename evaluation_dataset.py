"""
evaluation_dataset.py — Ground-truth dataset for multimodal RAG fact-checking.

50 claims about diagnostic medical imaging:
- CT
- MRI
- Ultrasound
- X-ray / mammography / fluoroscopy
- Nuclear medicine / PET / SPECT

Distribution:
  TRUE                   : 20 claims
  FALSE                  : 20 claims
  NOT ENOUGH INFORMATION : 10 claims
"""

EVALUATION_CLAIMS = [
    # TRUE
    {
        "claim": "CT scans use ionizing radiation to produce images of the body.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "radiation",
        "modality": "ct",
        "notes": "Basic CT mechanism.",
    },
    {
        "claim": "A CT scan can produce cross-sectional images of the body.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "mechanism",
        "modality": "ct",
        "notes": "General CT definition.",
    },
    {
        "claim": "Contrast dye may be injected intravenously before some CT scans.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "contrast",
        "modality": "ct",
        "notes": "Common CT contrast claim.",
    },
    {
        "claim": "Low-dose CT can be used for lung cancer screening in high-risk people.",
        "expected_verdict": "TRUE",
        "difficulty": "medium",
        "category": "clinical use",
        "modality": "ct",
        "notes": "Low-dose CT screening claim.",
    },
    {
        "claim": "MRI uses strong magnets and radio waves to create images.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "mechanism",
        "modality": "mri",
        "notes": "Basic MRI mechanism.",
    },
    {
        "claim": "MRI does not use ionizing radiation.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "radiation",
        "modality": "mri",
        "notes": "MRI radiation safety claim.",
    },
    {
        "claim": "Patients with certain implanted metal devices may need special screening before MRI.",
        "expected_verdict": "TRUE",
        "difficulty": "medium",
        "category": "safety",
        "modality": "mri",
        "notes": "MRI contraindication/safety claim.",
    },
    {
        "claim": "Gadolinium contrast may be used in some MRI exams.",
        "expected_verdict": "TRUE",
        "difficulty": "medium",
        "category": "contrast",
        "modality": "mri",
        "notes": "MRI contrast claim.",
    },
    {
        "claim": "Ultrasound uses high-frequency sound waves to make images.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "mechanism",
        "modality": "ultrasound",
        "notes": "Basic ultrasound mechanism.",
    },
    {
        "claim": "Pregnancy ultrasound uses sound waves to create a picture of the baby.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "clinical use",
        "modality": "ultrasound",
        "notes": "Pregnancy ultrasound claim.",
    },
    {
        "claim": "Doppler ultrasound can be used to evaluate blood flow.",
        "expected_verdict": "TRUE",
        "difficulty": "medium",
        "category": "clinical use",
        "modality": "ultrasound",
        "notes": "Doppler ultrasound use.",
    },
    {
        "claim": "Echocardiography is an ultrasound test used to examine the heart.",
        "expected_verdict": "TRUE",
        "difficulty": "medium",
        "category": "clinical use",
        "modality": "ultrasound",
        "notes": "Echo is ultrasound-based.",
    },
    {
        "claim": "X-rays use a form of radiation to create images of structures inside the body.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "radiation",
        "modality": "xray",
        "notes": "Basic X-ray mechanism.",
    },
    {
        "claim": "Chest X-rays can be used to look at the lungs and heart.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "clinical use",
        "modality": "xray",
        "notes": "Common chest X-ray use.",
    },
    {
        "claim": "Mammography is an X-ray imaging test used to examine breast tissue.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "clinical use",
        "modality": "xray",
        "notes": "Mammography basics.",
    },
    {
        "claim": "Fluoroscopy uses X-rays to create moving images of internal structures.",
        "expected_verdict": "TRUE",
        "difficulty": "medium",
        "category": "mechanism",
        "modality": "xray",
        "notes": "Fluoroscopy mechanism.",
    },
    {
        "claim": "PET scans use a radioactive substance called a tracer.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "mechanism",
        "modality": "nuclear",
        "notes": "Basic PET mechanism.",
    },
    {
        "claim": "A PET scan may be used in cancer evaluation.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "clinical use",
        "modality": "nuclear",
        "notes": "PET common clinical use.",
    },
    {
        "claim": "Nuclear medicine imaging can involve radioactive material.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "mechanism",
        "modality": "nuclear",
        "notes": "Basic nuclear medicine mechanism.",
    },
    {
        "claim": "A bone scan is a nuclear imaging test that uses a radioactive tracer.",
        "expected_verdict": "TRUE",
        "difficulty": "medium",
        "category": "clinical use",
        "modality": "nuclear",
        "notes": "Bone scan mechanism.",
    },

    # FALSE
    {
        "claim": "CT scans do not use any form of radiation.",
        "expected_verdict": "FALSE",
        "difficulty": "easy",
        "category": "radiation",
        "modality": "ct",
        "notes": "Contradicts CT radiation evidence.",
    },
    {
        "claim": "CT scans are completely safe for pregnant women with no possible risk to the fetus.",
        "expected_verdict": "FALSE",
        "difficulty": "medium",
        "category": "safety",
        "modality": "ct",
        "notes": "Absolute pregnancy safety claim.",
    },
    {
        "claim": "CT and MRI are the same imaging procedure.",
        "expected_verdict": "FALSE",
        "difficulty": "easy",
        "category": "modality comparison",
        "modality": "multi",
        "notes": "CT and MRI use different mechanisms.",
    },
    {
        "claim": "Low-dose CT exposes patients to more radiation than a standard CT scan.",
        "expected_verdict": "FALSE",
        "difficulty": "medium",
        "category": "radiation",
        "modality": "ct",
        "notes": "Low-dose CT is intended to reduce dose.",
    },
    {
        "claim": "MRI scans use ionizing radiation just like CT scans.",
        "expected_verdict": "FALSE",
        "difficulty": "easy",
        "category": "radiation",
        "modality": "multi",
        "notes": "MRI does not use ionizing radiation.",
    },
    {
        "claim": "MRI images are produced using high-frequency sound waves.",
        "expected_verdict": "FALSE",
        "difficulty": "easy",
        "category": "mechanism",
        "modality": "mri",
        "notes": "Sound waves correspond to ultrasound, not MRI.",
    },
    {
        "claim": "Every patient must be sedated before an MRI scan.",
        "expected_verdict": "FALSE",
        "difficulty": "medium",
        "category": "procedure",
        "modality": "mri",
        "notes": "Sedation is not routine for every MRI.",
    },
    {
        "claim": "Gadolinium contrast is always required for every MRI examination.",
        "expected_verdict": "FALSE",
        "difficulty": "medium",
        "category": "contrast",
        "modality": "mri",
        "notes": "Absolute contrast claim.",
    },
    {
        "claim": "Ultrasound uses ionizing radiation to generate images.",
        "expected_verdict": "FALSE",
        "difficulty": "easy",
        "category": "radiation",
        "modality": "ultrasound",
        "notes": "Ultrasound uses sound waves.",
    },
    {
        "claim": "Pregnancy ultrasound uses X-rays to image the fetus.",
        "expected_verdict": "FALSE",
        "difficulty": "easy",
        "category": "radiation",
        "modality": "ultrasound",
        "notes": "Pregnancy ultrasound uses sound waves.",
    },
    {
        "claim": "Doppler ultrasound cannot provide information about blood flow.",
        "expected_verdict": "FALSE",
        "difficulty": "medium",
        "category": "clinical use",
        "modality": "ultrasound",
        "notes": "Contradicts Doppler use.",
    },
    {
        "claim": "Echocardiography is a CT scan of the heart.",
        "expected_verdict": "FALSE",
        "difficulty": "medium",
        "category": "modality comparison",
        "modality": "multi",
        "notes": "Echo is ultrasound, not CT.",
    },
    {
        "claim": "X-rays use magnetic fields and radio waves instead of radiation.",
        "expected_verdict": "FALSE",
        "difficulty": "easy",
        "category": "mechanism",
        "modality": "xray",
        "notes": "Confuses X-ray with MRI.",
    },
    {
        "claim": "Mammography is an MRI test and does not involve X-rays.",
        "expected_verdict": "FALSE",
        "difficulty": "easy",
        "category": "modality comparison",
        "modality": "xray",
        "notes": "Mammography is X-ray imaging.",
    },
    {
        "claim": "Chest X-rays are used only to image bones and never the lungs.",
        "expected_verdict": "FALSE",
        "difficulty": "medium",
        "category": "clinical use",
        "modality": "xray",
        "notes": "Absolute claim contradicted by chest X-ray use.",
    },
    {
        "claim": "Fluoroscopy never uses X-rays.",
        "expected_verdict": "FALSE",
        "difficulty": "easy",
        "category": "mechanism",
        "modality": "xray",
        "notes": "Fluoroscopy uses X-rays.",
    },
    {
        "claim": "PET scans never involve radioactive tracers.",
        "expected_verdict": "FALSE",
        "difficulty": "easy",
        "category": "mechanism",
        "modality": "nuclear",
        "notes": "PET uses a radioactive tracer.",
    },
    {
        "claim": "Nuclear medicine imaging is identical to standard ultrasound.",
        "expected_verdict": "FALSE",
        "difficulty": "medium",
        "category": "modality comparison",
        "modality": "multi",
        "notes": "Different mechanisms.",
    },
    {
        "claim": "A bone scan is an MRI test that uses magnets instead of radioactive tracers.",
        "expected_verdict": "FALSE",
        "difficulty": "medium",
        "category": "modality comparison",
        "modality": "nuclear",
        "notes": "Bone scan is nuclear medicine.",
    },
    {
        "claim": "PET scans are completely harmless and expose the patient to no radiation.",
        "expected_verdict": "FALSE",
        "difficulty": "medium",
        "category": "safety",
        "modality": "nuclear",
        "notes": "Absolute no-radiation claim.",
    },

    # NOT ENOUGH INFORMATION
    {
        "claim": "The global CT scanner market will grow by exactly 5 percent annually over the next decade.",
        "expected_verdict": "NOT ENOUGH INFORMATION",
        "difficulty": "easy",
        "category": "market",
        "modality": "ct",
        "notes": "Market forecast outside medical corpus scope.",
    },
    {
        "claim": "MRI scanners manufactured by Siemens are always more accurate than scanners manufactured by Philips.",
        "expected_verdict": "NOT ENOUGH INFORMATION",
        "difficulty": "hard",
        "category": "vendor comparison",
        "modality": "mri",
        "notes": "Vendor accuracy comparison outside corpus.",
    },
    {
        "claim": "The average radiologist reads more than 100 ultrasound examinations per day.",
        "expected_verdict": "NOT ENOUGH INFORMATION",
        "difficulty": "medium",
        "category": "workflow",
        "modality": "ultrasound",
        "notes": "Radiologist workload statistics outside corpus.",
    },
    {
        "claim": "The price of a mammography machine in Europe increased by 12 percent in 2025.",
        "expected_verdict": "NOT ENOUGH INFORMATION",
        "difficulty": "easy",
        "category": "market",
        "modality": "xray",
        "notes": "Price/market claim outside corpus.",
    },
    {
        "claim": "PET scanner installation costs are lower in Spain than in France.",
        "expected_verdict": "NOT ENOUGH INFORMATION",
        "difficulty": "hard",
        "category": "economics",
        "modality": "nuclear",
        "notes": "Country-specific cost comparison outside corpus.",
    },
    {
        "claim": "A new artificial intelligence algorithm improves CT interpretation accuracy by exactly 23 percent.",
        "expected_verdict": "NOT ENOUGH INFORMATION",
        "difficulty": "hard",
        "category": "AI performance",
        "modality": "ct",
        "notes": "Specific AI performance benchmark not generally in corpus.",
    },
    {
        "claim": "The exact wavelength used in every hospital X-ray machine determines image resolution linearly.",
        "expected_verdict": "NOT ENOUGH INFORMATION",
        "difficulty": "hard",
        "category": "physics",
        "modality": "xray",
        "notes": "Highly technical universal physics claim.",
    },
    {
        "claim": "The first clinical ultrasound scanner was introduced in exactly 1958.",
        "expected_verdict": "NOT ENOUGH INFORMATION",
        "difficulty": "medium",
        "category": "history",
        "modality": "ultrasound",
        "notes": "Historical date likely outside corpus.",
    },
    {
        "claim": "The average waiting time for MRI in public hospitals is less than 10 days worldwide.",
        "expected_verdict": "NOT ENOUGH INFORMATION",
        "difficulty": "medium",
        "category": "workflow",
        "modality": "mri",
        "notes": "Global waiting-time statistic outside corpus.",
    },
    {
        "claim": "SPECT imaging is more cost-effective than PET imaging in all cancer patients.",
        "expected_verdict": "NOT ENOUGH INFORMATION",
        "difficulty": "hard",
        "category": "economics",
        "modality": "nuclear",
        "notes": "Absolute cost-effectiveness comparison outside corpus.",
    },
]


def get_by_verdict(verdict: str) -> list[dict]:
    return [c for c in EVALUATION_CLAIMS if c["expected_verdict"] == verdict]


def get_by_difficulty(difficulty: str) -> list[dict]:
    return [c for c in EVALUATION_CLAIMS if c["difficulty"] == difficulty]


def get_by_modality(modality: str) -> list[dict]:
    return [c for c in EVALUATION_CLAIMS if c.get("modality") == modality]


def print_summary():
    from collections import Counter

    verdicts = Counter(c["expected_verdict"] for c in EVALUATION_CLAIMS)
    difficulties = Counter(c["difficulty"] for c in EVALUATION_CLAIMS)
    categories = Counter(c["category"] for c in EVALUATION_CLAIMS)
    modalities = Counter(c.get("modality", "unknown") for c in EVALUATION_CLAIMS)

    print(f"\n{'=' * 60}")
    print("  MULTIMODAL EVALUATION DATASET SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Total claims: {len(EVALUATION_CLAIMS)}")

    print("\n  By verdict:")
    for verdict, n in verdicts.items():
        print(f"    {verdict:<30} {n:>3}")

    print("\n  By difficulty:")
    for difficulty, n in difficulties.items():
        print(f"    {difficulty:<30} {n:>3}")

    print("\n  By modality:")
    for modality, n in modalities.items():
        print(f"    {modality:<30} {n:>3}")

    print("\n  By category:")
    for category, n in sorted(categories.items(), key=lambda x: -x[1]):
        print(f"    {category:<30} {n:>3}")

    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    print_summary()