# evaluation_dataset_120_claims.py

EVALUATION_CLAIMS = [

# =========================
# TRUE (40)
# =========================

{"claim": "CT scans use ionizing radiation to produce images of the body.", "expected_verdict": "TRUE", "difficulty": "easy", "category": "radiation", "modality": "ct", "notes": ""},
{"claim": "A CT scan can produce cross-sectional images of the body.", "expected_verdict": "TRUE", "difficulty": "easy", "category": "mechanism", "modality": "ct", "notes": ""},
{"claim": "Contrast dye may be injected intravenously before some CT scans.", "expected_verdict": "TRUE", "difficulty": "easy", "category": "contrast", "modality": "ct", "notes": ""},
{"claim": "Low-dose CT can be used for lung cancer screening in high-risk people.", "expected_verdict": "TRUE", "difficulty": "medium", "category": "clinical use", "modality": "ct", "notes": ""},
{"claim": "MRI uses strong magnets and radio waves to create images.", "expected_verdict": "TRUE", "difficulty": "easy", "category": "mechanism", "modality": "mri", "notes": ""},
{"claim": "MRI does not use ionizing radiation.", "expected_verdict": "TRUE", "difficulty": "easy", "category": "radiation", "modality": "mri", "notes": ""},
{"claim": "Patients with certain implanted metal devices may need screening before MRI.", "expected_verdict": "TRUE", "difficulty": "medium", "category": "safety", "modality": "mri", "notes": ""},
{"claim": "Gadolinium contrast may be used in some MRI exams.", "expected_verdict": "TRUE", "difficulty": "medium", "category": "contrast", "modality": "mri", "notes": ""},
{"claim": "Ultrasound uses high-frequency sound waves to make images.", "expected_verdict": "TRUE", "difficulty": "easy", "category": "mechanism", "modality": "ultrasound", "notes": ""},
{"claim": "Doppler ultrasound can evaluate blood flow.", "expected_verdict": "TRUE", "difficulty": "medium", "category": "clinical use", "modality": "ultrasound", "notes": ""},
{"claim": "Echocardiography is an ultrasound test used to examine the heart.", "expected_verdict": "TRUE", "difficulty": "medium", "category": "clinical use", "modality": "ultrasound", "notes": ""},
{"claim": "X-rays use radiation to create images inside the body.", "expected_verdict": "TRUE", "difficulty": "easy", "category": "radiation", "modality": "xray", "notes": ""},
{"claim": "Chest X-rays can be used to examine the lungs.", "expected_verdict": "TRUE", "difficulty": "easy", "category": "clinical use", "modality": "xray", "notes": ""},
{"claim": "Mammography is an X-ray imaging test for breast tissue.", "expected_verdict": "TRUE", "difficulty": "easy", "category": "clinical use", "modality": "xray", "notes": ""},
{"claim": "Fluoroscopy uses X-rays to produce real-time images.", "expected_verdict": "TRUE", "difficulty": "medium", "category": "mechanism", "modality": "xray", "notes": ""},
{"claim": "PET scans use radioactive tracers.", "expected_verdict": "TRUE", "difficulty": "easy", "category": "mechanism", "modality": "nuclear", "notes": ""},
{"claim": "PET imaging can be used in cancer diagnosis.", "expected_verdict": "TRUE", "difficulty": "easy", "category": "clinical use", "modality": "nuclear", "notes": ""},
{"claim": "Nuclear medicine imaging involves radioactive materials.", "expected_verdict": "TRUE", "difficulty": "easy", "category": "mechanism", "modality": "nuclear", "notes": ""},
{"claim": "Bone scans use radioactive tracers.", "expected_verdict": "TRUE", "difficulty": "medium", "category": "clinical use", "modality": "nuclear", "notes": ""},
{"claim": "MRI is commonly used to image soft tissues.", "expected_verdict": "TRUE", "difficulty": "easy", "category": "clinical use", "modality": "mri", "notes": ""},
{"claim": "CT imaging can detect internal bleeding.", "expected_verdict": "TRUE", "difficulty": "medium", "category": "clinical use", "modality": "ct", "notes": ""},
{"claim": "Ultrasound allows real-time imaging.", "expected_verdict": "TRUE", "difficulty": "easy", "category": "mechanism", "modality": "ultrasound", "notes": ""},
{"claim": "X-rays are used to diagnose fractures.", "expected_verdict": "TRUE", "difficulty": "easy", "category": "clinical use", "modality": "xray", "notes": ""},
{"claim": "PET imaging shows metabolic activity.", "expected_verdict": "TRUE", "difficulty": "medium", "category": "mechanism", "modality": "nuclear", "notes": ""},
{"claim": "MRI scanners rely on magnetic fields.", "expected_verdict": "TRUE", "difficulty": "easy", "category": "mechanism", "modality": "mri", "notes": ""},
{"claim": "CT scans may require contrast agents.", "expected_verdict": "TRUE", "difficulty": "easy", "category": "contrast", "modality": "ct", "notes": ""},
{"claim": "Doppler ultrasound measures blood movement.", "expected_verdict": "TRUE", "difficulty": "medium", "category": "clinical use", "modality": "ultrasound", "notes": ""},
{"claim": "Fluoroscopy is used during interventional procedures.", "expected_verdict": "TRUE", "difficulty": "medium", "category": "clinical use", "modality": "xray", "notes": ""},
{"claim": "Nuclear imaging depends on radioactive decay.", "expected_verdict": "TRUE", "difficulty": "medium", "category": "mechanism", "modality": "nuclear", "notes": ""},
{"claim": "MRI avoids radiation exposure.", "expected_verdict": "TRUE", "difficulty": "easy", "category": "radiation", "modality": "mri", "notes": ""},
{"claim": "Ultrasound is safe for fetal imaging.", "expected_verdict": "TRUE", "difficulty": "easy", "category": "safety", "modality": "ultrasound", "notes": ""},
{"claim": "CT scans are used in emergency diagnostics.", "expected_verdict": "TRUE", "difficulty": "medium", "category": "clinical use", "modality": "ct", "notes": ""},
{"claim": "X-rays are widely used in medical imaging.", "expected_verdict": "TRUE", "difficulty": "easy", "category": "clinical use", "modality": "xray", "notes": ""},
{"claim": "PET scans are used in oncology.", "expected_verdict": "TRUE", "difficulty": "easy", "category": "clinical use", "modality": "nuclear", "notes": ""},
{"claim": "MRI scans can take longer than CT scans.", "expected_verdict": "TRUE", "difficulty": "medium", "category": "workflow", "modality": "mri", "notes": ""},
{"claim": "Ultrasound is portable compared to other imaging methods.", "expected_verdict": "TRUE", "difficulty": "medium", "category": "technology", "modality": "ultrasound", "notes": ""},
{"claim": "CT imaging provides detailed anatomical structures.", "expected_verdict": "TRUE", "difficulty": "medium", "category": "mechanism", "modality": "ct", "notes": ""},
{"claim": "X-ray imaging is fast and widely available.", "expected_verdict": "TRUE", "difficulty": "easy", "category": "workflow", "modality": "xray", "notes": ""},
{"claim": "PET scans can detect functional abnormalities.", "expected_verdict": "TRUE", "difficulty": "medium", "category": "clinical use", "modality": "nuclear", "notes": ""},
{"claim": "MRI provides high contrast for soft tissues.", "expected_verdict": "TRUE", "difficulty": "medium", "category": "mechanism", "modality": "mri", "notes": ""},

# =========================
# FALSE (40)
# =========================

{"claim": "CT scans do not use radiation.", "expected_verdict": "FALSE", "difficulty": "easy", "category": "radiation", "modality": "ct", "notes": ""},
{"claim": "MRI uses X-rays.", "expected_verdict": "FALSE", "difficulty": "easy", "category": "mechanism", "modality": "mri", "notes": ""},
{"claim": "Ultrasound uses ionizing radiation.", "expected_verdict": "FALSE", "difficulty": "easy", "category": "radiation", "modality": "ultrasound", "notes": ""},
{"claim": "PET scans do not use tracers.", "expected_verdict": "FALSE", "difficulty": "easy", "category": "mechanism", "modality": "nuclear", "notes": ""},
{"claim": "X-rays do not involve radiation.", "expected_verdict": "FALSE", "difficulty": "easy", "category": "radiation", "modality": "xray", "notes": ""},
{"claim": "MRI scanners work without magnets.", "expected_verdict": "FALSE", "difficulty": "easy", "category": "mechanism", "modality": "mri", "notes": ""},
{"claim": "CT scans cannot detect tumors.", "expected_verdict": "FALSE", "difficulty": "medium", "category": "clinical use", "modality": "ct", "notes": ""},
{"claim": "Ultrasound cannot be used in pregnancy.", "expected_verdict": "FALSE", "difficulty": "easy", "category": "clinical use", "modality": "ultrasound", "notes": ""},
{"claim": "Fluoroscopy produces only static images.", "expected_verdict": "FALSE", "difficulty": "medium", "category": "mechanism", "modality": "xray", "notes": ""},
{"claim": "PET imaging shows only anatomical structure.", "expected_verdict": "FALSE", "difficulty": "medium", "category": "mechanism", "modality": "nuclear", "notes": ""},
{"claim": "MRI always requires sedation.", "expected_verdict": "FALSE", "difficulty": "medium", "category": "procedure", "modality": "mri", "notes": ""},
{"claim": "CT scans are never used in emergencies.", "expected_verdict": "FALSE", "difficulty": "medium", "category": "clinical use", "modality": "ct", "notes": ""},
{"claim": "Ultrasound uses radioactive tracers.", "expected_verdict": "FALSE", "difficulty": "easy", "category": "mechanism", "modality": "ultrasound", "notes": ""},
{"claim": "X-rays use magnetic fields.", "expected_verdict": "FALSE", "difficulty": "easy", "category": "mechanism", "modality": "xray", "notes": ""},
{"claim": "PET scans are radiation-free.", "expected_verdict": "FALSE", "difficulty": "medium", "category": "radiation", "modality": "nuclear", "notes": ""},
{"claim": "MRI produces images using sound waves.", "expected_verdict": "FALSE", "difficulty": "easy", "category": "mechanism", "modality": "mri", "notes": ""},
{"claim": "CT scans do not produce cross-sectional images.", "expected_verdict": "FALSE", "difficulty": "easy", "category": "mechanism", "modality": "ct", "notes": ""},
{"claim": "Ultrasound cannot visualize blood flow.", "expected_verdict": "FALSE", "difficulty": "medium", "category": "clinical use", "modality": "ultrasound", "notes": ""},
{"claim": "X-rays are only used for bones.", "expected_verdict": "FALSE", "difficulty": "medium", "category": "clinical use", "modality": "xray", "notes": ""},
{"claim": "PET scans do not detect cancer.", "expected_verdict": "FALSE", "difficulty": "easy", "category": "clinical use", "modality": "nuclear", "notes": ""},
{"claim": "MRI exposes patients to radiation.", "expected_verdict": "FALSE", "difficulty": "easy", "category": "radiation", "modality": "mri", "notes": ""},
{"claim": "CT scans never use contrast.", "expected_verdict": "FALSE", "difficulty": "medium", "category": "contrast", "modality": "ct", "notes": ""},
{"claim": "Ultrasound imaging is always invasive.", "expected_verdict": "FALSE", "difficulty": "medium", "category": "procedure", "modality": "ultrasound", "notes": ""},
{"claim": "X-rays cannot image the chest.", "expected_verdict": "FALSE", "difficulty": "easy", "category": "clinical use", "modality": "xray", "notes": ""},
{"claim": "PET scans are used only in cardiology.", "expected_verdict": "FALSE", "difficulty": "medium", "category": "clinical use", "modality": "nuclear", "notes": ""},
{"claim": "MRI scanners are portable handheld devices.", "expected_verdict": "FALSE", "difficulty": "medium", "category": "technology", "modality": "mri", "notes": ""},
{"claim": "CT imaging cannot visualize organs.", "expected_verdict": "FALSE", "difficulty": "easy", "category": "clinical use", "modality": "ct", "notes": ""},
{"claim": "Ultrasound requires radiation shielding.", "expected_verdict": "FALSE", "difficulty": "medium", "category": "safety", "modality": "ultrasound", "notes": ""},
{"claim": "X-rays cannot be used in emergency care.", "expected_verdict": "FALSE", "difficulty": "medium", "category": "clinical use", "modality": "xray", "notes": ""},
{"claim": "PET scans do not involve physics principles.", "expected_verdict": "FALSE", "difficulty": "hard", "category": "mechanism", "modality": "nuclear", "notes": ""},
{"claim": "MRI scans are faster than all CT scans.", "expected_verdict": "FALSE", "difficulty": "medium", "category": "workflow", "modality": "mri", "notes": ""},
{"claim": "CT scans never produce detailed images.", "expected_verdict": "FALSE", "difficulty": "easy", "category": "mechanism", "modality": "ct", "notes": ""},
{"claim": "Ultrasound cannot be used in cardiology.", "expected_verdict": "FALSE", "difficulty": "medium", "category": "clinical use", "modality": "ultrasound", "notes": ""},
{"claim": "X-ray machines do not exist in hospitals.", "expected_verdict": "FALSE", "difficulty": "easy", "category": "technology", "modality": "xray", "notes": ""},
{"claim": "PET scans never use imaging technology.", "expected_verdict": "FALSE", "difficulty": "easy", "category": "mechanism", "modality": "nuclear", "notes": ""},
{"claim": "MRI cannot produce detailed images.", "expected_verdict": "FALSE", "difficulty": "medium", "category": "mechanism", "modality": "mri", "notes": ""},
{"claim": "CT scans do not involve scanners.", "expected_verdict": "FALSE", "difficulty": "easy", "category": "technology", "modality": "ct", "notes": ""},
{"claim": "Ultrasound images are always blurry.", "expected_verdict": "FALSE", "difficulty": "medium", "category": "quality", "modality": "ultrasound", "notes": ""},
{"claim": "X-rays cannot detect infections.", "expected_verdict": "FALSE", "difficulty": "medium", "category": "clinical use", "modality": "xray", "notes": ""},
{"claim": "PET scans are not used in medicine.", "expected_verdict": "FALSE", "difficulty": "easy", "category": "clinical use", "modality": "nuclear", "notes": ""},

# =========================
# NOT ENOUGH INFORMATION (40)
# =========================

{"claim": "MRI improves diagnosis accuracy by exactly 30 percent.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "hard", "category": "performance", "modality": "mri", "notes": ""},
{"claim": "CT scans take exactly 5 minutes worldwide.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "medium", "category": "workflow", "modality": "ct", "notes": ""},
{"claim": "Ultrasound is more accurate than MRI in all cases.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "hard", "category": "comparison", "modality": "multi", "notes": ""},
{"claim": "X-rays are cheaper than MRI in every country.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "medium", "category": "economics", "modality": "xray", "notes": ""},
{"claim": "PET scans increase survival rates by 20 percent.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "hard", "category": "outcome", "modality": "nuclear", "notes": ""},
{"claim": "MRI machines from one brand are always better than others.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "hard", "category": "technology", "modality": "mri", "notes": ""},
{"claim": "All CT scanners have identical resolution.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "medium", "category": "technology", "modality": "ct", "notes": ""},
{"claim": "Ultrasound eliminates the need for CT scans.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "hard", "category": "clinical comparison", "modality": "multi", "notes": ""},
{"claim": "X-ray exposure always causes long-term damage.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "hard", "category": "safety", "modality": "xray", "notes": ""},
{"claim": "PET scanners are cheaper than CT scanners globally.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "medium", "category": "economics", "modality": "nuclear", "notes": ""},
{"claim": "MRI waiting times are under 3 days worldwide.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "medium", "category": "workflow", "modality": "mri", "notes": ""},
{"claim": "CT scans detect all diseases.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "hard", "category": "clinical use", "modality": "ct", "notes": ""},
{"claim": "Ultrasound devices double diagnosis speed.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "hard", "category": "performance", "modality": "ultrasound", "notes": ""},
{"claim": "X-rays always require hospital admission.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "medium", "category": "procedure", "modality": "xray", "notes": ""},
{"claim": "PET scans replace all other imaging modalities.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "hard", "category": "comparison", "modality": "multi", "notes": ""},
{"claim": "MRI scans are free in all healthcare systems.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "medium", "category": "economics", "modality": "mri", "notes": ""},
{"claim": "CT imaging reduces mortality in all patients.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "hard", "category": "outcome", "modality": "ct", "notes": ""},
{"claim": "Ultrasound is always better than MRI.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "hard", "category": "comparison", "modality": "multi", "notes": ""},
{"claim": "X-rays are obsolete in modern medicine.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "medium", "category": "technology", "modality": "xray", "notes": ""},
{"claim": "PET scans are used in all hospitals.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "medium", "category": "availability", "modality": "nuclear", "notes": ""},
{"claim": "MRI accuracy is exactly 95 percent.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "hard", "category": "performance", "modality": "mri", "notes": ""},
{"claim": "CT scans cost exactly 200 euros everywhere.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "medium", "category": "economics", "modality": "ct", "notes": ""},
{"claim": "Ultrasound reduces diagnosis errors universally.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "hard", "category": "performance", "modality": "ultrasound", "notes": ""},
{"claim": "X-ray machines last exactly 10 years.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "medium", "category": "technology", "modality": "xray", "notes": ""},
{"claim": "PET imaging guarantees early cancer detection.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "hard", "category": "clinical use", "modality": "nuclear", "notes": ""},
{"claim": "MRI is always the best imaging modality.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "hard", "category": "comparison", "modality": "multi", "notes": ""},
{"claim": "CT scans replace MRI completely.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "hard", "category": "comparison", "modality": "multi", "notes": ""},
{"claim": "Ultrasound scans take less than 1 minute.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "medium", "category": "workflow", "modality": "ultrasound", "notes": ""},
{"claim": "X-rays are banned in some countries.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "medium", "category": "policy", "modality": "xray", "notes": ""},
{"claim": "PET scans always detect tumors early.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "hard", "category": "clinical use", "modality": "nuclear", "notes": ""},
{"claim": "MRI machines consume the same energy globally.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "medium", "category": "technology", "modality": "mri", "notes": ""},
{"claim": "CT imaging is always safe for all patients.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "medium", "category": "safety", "modality": "ct", "notes": ""},
{"claim": "Ultrasound replaces all imaging techniques.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "hard", "category": "comparison", "modality": "multi", "notes": ""},
{"claim": "X-rays are more accurate than MRI.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "hard", "category": "comparison", "modality": "multi", "notes": ""},
{"claim": "PET imaging is always required for cancer diagnosis.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "hard", "category": "clinical use", "modality": "nuclear", "notes": ""},
{"claim": "MRI scans are always available immediately.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "medium", "category": "workflow", "modality": "mri", "notes": ""},
{"claim": "CT scanners are identical worldwide.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "medium", "category": "technology", "modality": "ct", "notes": ""},
{"claim": "Ultrasound accuracy is fixed across devices.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "medium", "category": "technology", "modality": "ultrasound", "notes": ""},
{"claim": "X-ray imaging is unnecessary in modern medicine.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "medium", "category": "technology", "modality": "xray", "notes": ""},
{"claim": "PET scans are the cheapest imaging technique.", "expected_verdict": "NOT ENOUGH INFORMATION", "difficulty": "medium", "category": "economics", "modality": "nuclear", "notes": ""},

]

MULTILINGUAL_EVALUATION_CLAIMS = [
    # TRUE
    {
        "claim": "La tomografía computarizada utiliza radiación ionizante para producir imágenes del cuerpo.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "radiation",
        "modality": "ct",
        "language": "es",
        "notes": "Spanish translation of CT radiation claim.",
    },
    {
        "claim": "La resonancia magnética no utiliza radiación ionizante.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "radiation",
        "modality": "mri",
        "language": "es",
        "notes": "Spanish translation of MRI radiation claim.",
    },
    {
        "claim": "La ecografía utiliza ondas sonoras de alta frecuencia para crear imágenes.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "mechanism",
        "modality": "ultrasound",
        "language": "es",
        "notes": "Spanish translation of ultrasound mechanism claim.",
    },
    {
        "claim": "La mamografía es una prueba de imagen basada en rayos X para examinar el tejido mamario.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "clinical use",
        "modality": "xray",
        "language": "es",
        "notes": "Spanish translation of mammography claim.",
    },
    {
        "claim": "Las exploraciones PET utilizan trazadores radiactivos.",
        "expected_verdict": "TRUE",
        "difficulty": "easy",
        "category": "mechanism",
        "modality": "nuclear",
        "language": "es",
        "notes": "Spanish translation of PET tracer claim.",
    },

    # FALSE
    {
        "claim": "La tomografía computarizada no utiliza ningún tipo de radiación.",
        "expected_verdict": "FALSE",
        "difficulty": "easy",
        "category": "radiation",
        "modality": "ct",
        "language": "es",
        "notes": "Spanish false CT radiation claim.",
    },
    {
        "claim": "La resonancia magnética utiliza rayos X igual que la tomografía computarizada.",
        "expected_verdict": "FALSE",
        "difficulty": "easy",
        "category": "radiation",
        "modality": "multi",
        "language": "es",
        "notes": "Spanish false MRI/CT comparison.",
    },
    {
        "claim": "La ecografía utiliza radiación ionizante para generar imágenes.",
        "expected_verdict": "FALSE",
        "difficulty": "easy",
        "category": "radiation",
        "modality": "ultrasound",
        "language": "es",
        "notes": "Spanish false ultrasound radiation claim.",
    },
    {
        "claim": "La fluoroscopia nunca utiliza rayos X.",
        "expected_verdict": "FALSE",
        "difficulty": "easy",
        "category": "mechanism",
        "modality": "xray",
        "language": "es",
        "notes": "Spanish false fluoroscopy claim.",
    },
    {
        "claim": "Las exploraciones PET nunca utilizan trazadores radiactivos.",
        "expected_verdict": "FALSE",
        "difficulty": "easy",
        "category": "mechanism",
        "modality": "nuclear",
        "language": "es",
        "notes": "Spanish false PET tracer claim.",
    },

    # NOT ENOUGH INFORMATION
    {
        "claim": "El precio de una máquina de mamografía en Europa aumentó exactamente un 12 por ciento en 2025.",
        "expected_verdict": "NOT ENOUGH INFORMATION",
        "difficulty": "easy",
        "category": "market",
        "modality": "xray",
        "language": "es",
        "notes": "Market claim outside corpus.",
    },
    {
        "claim": "Los escáneres de resonancia magnética de Siemens son siempre más precisos que los de Philips.",
        "expected_verdict": "NOT ENOUGH INFORMATION",
        "difficulty": "hard",
        "category": "vendor comparison",
        "modality": "mri",
        "language": "es",
        "notes": "Vendor comparison outside corpus.",
    },
    {
        "claim": "Los costes de instalación de un PET son más bajos en España que en Francia.",
        "expected_verdict": "NOT ENOUGH INFORMATION",
        "difficulty": "hard",
        "category": "economics",
        "modality": "nuclear",
        "language": "es",
        "notes": "Country-specific cost comparison outside corpus.",
    },
]

def get_by_verdict(verdict):
    return [c for c in EVALUATION_CLAIMS if c["expected_verdict"] == verdict]

def get_by_difficulty(difficulty):
    return [c for c in EVALUATION_CLAIMS if c["difficulty"] == difficulty]

def get_by_modality(modality):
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