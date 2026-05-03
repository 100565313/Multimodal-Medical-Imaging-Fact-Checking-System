"""
config.py — Central configuration for multimodal medical imaging corpus.
"""

from pathlib import Path

BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "output"
MERGED_FILE = OUTPUT_DIR / "corpus_imaging.jsonl"
LOG_FILE = OUTPUT_DIR / "collector.log"

MAX_ARTICLES_MEDLINEPLUS = 250
MAX_ARTICLES_PUBMED = 400

MAX_ARTICLES_MEDLINEPLUS_BY_MODALITY = {
    "ct": 50,
    "mri": 50,
    "ultrasound": 50,
    "xray": 50,
    "nuclear": 50,
}

MAX_ARTICLES_PUBMED_BY_MODALITY = {
    "ct": 80,
    "mri": 80,
    "ultrasound": 80,
    "xray": 80,
    "nuclear": 80,
}

MODALITIES = ["ct", "mri", "ultrasound", "xray", "nuclear"]

MIN_TITLE_CHARS = 5
MIN_SECTION_WORDS = 8
MIN_ARTICLE_WORDS = 40
MIN_ABSTRACT_WORDS = 30
MIN_SECTIONS_NEEDED = 1

SLEEP_BETWEEN_REQUESTS = 0.4
SLEEP_ON_ERROR = 5.0
MAX_RETRIES = 3

PUBMED_BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
PUBMED_SEARCH = f"{PUBMED_BASE}/esearch.fcgi"
PUBMED_FETCH = f"{PUBMED_BASE}/efetch.fcgi"
PUBMED_LINK = f"{PUBMED_BASE}/elink.fcgi"

PUBMED_BATCH = 100
PMC_BATCH = 20
PUBMED_EMAIL = "research@example.edu"
PUBMED_TOOL = "ImagingFactCheckerCorpus"

PUBMED_YEAR_FILTER = ' AND ("2022"[dp] : "3000"[dp])'

PUBMED_QUERIES_BY_MODALITY = {
    "ct": [
        '"Tomography, X-Ray Computed"[MeSH]',
        '"Low-dose CT"[tiab] OR "low dose computed tomography"[tiab]',
        '"CT angiography"[tiab] OR "Angiography, CT"[tiab]',
        '"Contrast Media"[MeSH] AND "Tomography, X-Ray Computed"[MeSH]',
        '"Radiation Dosage"[MeSH] AND "Tomography, X-Ray Computed"[MeSH]',
    ],
    "mri": [
        '"Magnetic Resonance Imaging"[MeSH]',
        '"MRI safety"[tiab] OR "MRI contraindications"[tiab]',
        '"Gadolinium"[tiab] AND "Magnetic Resonance Imaging"[MeSH]',
        '"Magnetic Resonance Angiography"[MeSH]',
    ],
    "ultrasound": [
        '"Ultrasonography"[MeSH]',
        '"Echocardiography"[MeSH]',
        '"Ultrasonography, Doppler"[MeSH]',
        '"Ultrasonography, Prenatal"[MeSH]',
        '"Point-of-Care Ultrasonography"[tiab] OR "POCUS"[tiab]',
    ],
    "xray": [
        '"Radiography"[MeSH]',
        '"Radiography, Thoracic"[MeSH]',
        '"Mammography"[MeSH]',
        '"Fluoroscopy"[MeSH]',
        '"Chest X-ray"[tiab] OR "chest radiograph"[tiab]',
    ],
    "nuclear": [
        '"Nuclear Medicine"[MeSH]',
        '"Radionuclide Imaging"[MeSH]',
        '"Positron-Emission Tomography"[MeSH]',
        '"Tomography, Emission-Computed, Single-Photon"[MeSH]',
        '"PET-CT"[tiab] OR "PET/CT"[tiab]',
    ],
}

MEDLINEPLUS_BASE = "https://medlineplus.gov"

MEDLINEPLUS_SEEDS_BY_MODALITY = {
    "ct": [
        "https://medlineplus.gov/ctscans.html",
        "https://medlineplus.gov/ency/article/003330.htm",
        "https://medlineplus.gov/ency/article/007328.htm",
        "https://medlineplus.gov/ency/article/007369.htm",
    ],
    "mri": [
        "https://medlineplus.gov/mri.html",
        "https://medlineplus.gov/ency/article/003335.htm",
        "https://medlineplus.gov/ency/article/007220.htm",
    ],
    "ultrasound": [
        "https://medlineplus.gov/ultrasound.html",
        "https://medlineplus.gov/ency/article/003336.htm",
        "https://medlineplus.gov/ency/article/003341.htm",
    ],
    "xray": [
        "https://medlineplus.gov/xrays.html",
        "https://medlineplus.gov/ency/article/003808.htm",
        "https://medlineplus.gov/ency/article/003342.htm",
    ],
    "nuclear": [
        "https://medlineplus.gov/nuclearmedicine.html",
        "https://medlineplus.gov/ency/article/007342.htm",
        "https://medlineplus.gov/radiationexposure.html",
    ],
}

MEDLINEPLUS_IMAGING_SEEDS = [
    url
    for urls in MEDLINEPLUS_SEEDS_BY_MODALITY.values()
    for url in urls
]

MEDLINEPLUS_SKIP_SECTIONS = {
    "references",
    "review date",
    "related medlineplus health topics",
    "find a doctor",
    "clinical trials",
    "journal articles",
    "national organizations",
    "learn more",
    "images",
    "go to",
}

NON_ENGLISH_TITLE_MARKERS = [
    "tomografía", "tomografia", "resonancia", "gammagrafía", "gammagrafia",
    "procedimientos", "reparación", "reparacion", "cardíaco", "cardiaco",
    "corazón", "corazon", "tórax", "torax", "cabeza", "cuello",
    "tc torácica", "tc abdominal", "tc cerebral",
]