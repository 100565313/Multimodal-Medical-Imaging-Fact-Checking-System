"""
config.py — Central configuration for the medical imaging corpus collector.

All parameters live here. Changing something here propagates everywhere.
"""

from pathlib import Path

# ── Output paths ──────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
OUTPUT_DIR  = BASE_DIR / "output"
MERGED_FILE = OUTPUT_DIR / "corpus_imaging.jsonl"  # one JSON doc per line
LOG_FILE    = OUTPUT_DIR / "collector.log"

# ── Collection limits ─────────────────────────────────────────────────
MAX_ARTICLES_MEDLINEPLUS = 200
MAX_ARTICLES_PUBMED      = 400   # reduced — we now fetch full text when possible

# ── Quality filters (empty content guards) ────────────────────────────
MIN_ABSTRACT_WORDS   = 30    # PubMed abstracts shorter than this are skipped
MIN_SECTION_WORDS    = 8     # section text shorter than this is dropped
MIN_ARTICLE_WORDS    = 40    # whole article must have at least this many words
MIN_SECTIONS_NEEDED  = 1     # article must have at least N valid sections
MIN_TITLE_CHARS      = 5     # titles shorter than this are dropped

# ── Rate limiting ─────────────────────────────────────────────────────
SLEEP_BETWEEN_REQUESTS = 0.4   # seconds between requests (~2.5 req/s, NIH asks ≤3)
SLEEP_ON_ERROR         = 5.0   # seconds to wait after an HTTP error
MAX_RETRIES            = 3     # retries before giving up on a URL

# ── PubMed / PMC E-utilities API ──────────────────────────────────────
# Official NCBI API — always available, no authentication needed
# Docs: https://www.ncbi.nlm.nih.gov/books/NBK25499/
PUBMED_BASE   = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
PUBMED_SEARCH = f"{PUBMED_BASE}/esearch.fcgi"
PUBMED_FETCH  = f"{PUBMED_BASE}/efetch.fcgi"
PUBMED_LINK   = f"{PUBMED_BASE}/elink.fcgi"    # for PMC ID lookup
PUBMED_BATCH  = 100     # records per EFetch call (NCBI recommends ≤200)
PMC_BATCH     = 20      # records per PMC EFetch call (full-text XML is large)
PUBMED_EMAIL  = "research@example.edu"   # good practice — NCBI can contact you
PUBMED_TOOL   = "ImagingCorpusCollector"

# ── PubMed queries organised by imaging modality ──────────────────────
# Format: "term[field]" — [MeSH] = controlled vocabulary, [tiab] = title/abstract

PUBMED_QUERIES_BY_MODALITY: dict[str, list[str]] = {

    # ── CT / Computed Tomography ──────────────────────────────────────
    "ct": [
        '"Tomography, X-Ray Computed"[MeSH]',
        '"Tomography, X-Ray Computed"[MeSH] AND "Head"[MeSH]',
        '"Tomography, X-Ray Computed"[MeSH] AND "Thorax"[MeSH]',
        '"Tomography, X-Ray Computed"[MeSH] AND "Abdomen"[MeSH]',
        '"Tomography, X-Ray Computed"[MeSH] AND "Spine"[MeSH]',
        '"Angiography, CT"[tiab] OR "CT angiography"[tiab]',
        '"Dual Energy CT"[tiab] OR "Dual-Energy Computed Tomography"[MeSH]',
        '"CT perfusion"[tiab] OR "Perfusion CT"[tiab]',
        '"Low-dose CT"[tiab] OR "Low dose computed tomography"[tiab]',
        '"Tomography, X-Ray Computed"[MeSH] AND "Pulmonary Embolism"[MeSH]',
        '"Tomography, X-Ray Computed"[MeSH] AND "Lung Neoplasms"[MeSH]',
        '"Tomography, X-Ray Computed"[MeSH] AND "Coronary Artery Disease"[MeSH]',
        '"Tomography, X-Ray Computed"[MeSH] AND "Stroke"[MeSH]',
        '"Tomography, X-Ray Computed"[MeSH] AND "Kidney Calculi"[MeSH]',
        '"Radiation Dosage"[MeSH] AND "Tomography, X-Ray Computed"[MeSH]',
        '"Contrast Media"[MeSH] AND "Tomography, X-Ray Computed"[MeSH]',
        '"Tomography, X-Ray Computed"[MeSH] AND "Child"[MeSH]',
        '"Tomography, X-Ray Computed"[MeSH] AND "Emergency Medicine"[MeSH]',
    ],

    # ── MRI / Magnetic Resonance Imaging ─────────────────────────────
    "mri": [
        '"Magnetic Resonance Imaging"[MeSH]',
        '"Magnetic Resonance Imaging"[MeSH] AND "Brain"[MeSH]',
        '"Magnetic Resonance Imaging"[MeSH] AND "Spine"[MeSH]',
        '"Magnetic Resonance Imaging"[MeSH] AND "Heart"[MeSH]',
        '"Magnetic Resonance Imaging"[MeSH] AND "Breast Neoplasms"[MeSH]',
        '"Magnetic Resonance Angiography"[MeSH]',
        '"Diffusion Tensor Imaging"[MeSH]',
        '"Functional MRI"[tiab] OR "fMRI"[tiab]',
        '"Gadolinium"[tiab] AND "Magnetic Resonance Imaging"[MeSH]',
        '"MRI safety"[tiab] OR "MRI contraindications"[tiab]',
        '"Magnetic Resonance Imaging"[MeSH] AND "Stroke"[MeSH]',
        '"Magnetic Resonance Imaging"[MeSH] AND "Multiple Sclerosis"[MeSH]',
    ],

    # ── Ultrasound / Sonography ───────────────────────────────────────
    "ultrasound": [
        '"Ultrasonography"[MeSH]',
        '"Echocardiography"[MeSH]',
        '"Ultrasonography, Prenatal"[MeSH]',
        '"Ultrasonography"[MeSH] AND "Abdomen"[MeSH]',
        '"Ultrasonography, Doppler"[MeSH]',
        '"Point-of-Care Ultrasonography"[tiab] OR "POCUS"[tiab]',
        '"Ultrasonography"[MeSH] AND "Thyroid Gland"[MeSH]',
        '"Ultrasonography"[MeSH] AND "Breast"[MeSH]',
        '"Ultrasound contrast agents"[tiab] OR "microbubble"[tiab]',
    ],

    # ── X-ray / Radiography ───────────────────────────────────────────
    "xray": [
        '"Radiography"[MeSH]',
        '"Radiography, Thoracic"[MeSH]',
        '"Mammography"[MeSH]',
        '"Fluoroscopy"[MeSH]',
        '"Dual-Energy X-Ray Absorptiometry"[MeSH]',
        '"Radiography"[MeSH] AND "Fractures, Bone"[MeSH]',
        '"Chest radiograph"[tiab] OR "chest X-ray"[tiab]',
        '"Digital mammography"[tiab] OR "tomosynthesis"[tiab]',
    ],

    # ── Nuclear Medicine / PET / SPECT ────────────────────────────────
    "nuclear": [
        '"Positron-Emission Tomography"[MeSH]',
        '"Tomography, Emission-Computed, Single-Photon"[MeSH]',
        '"PET-CT"[tiab] OR "PET/CT"[tiab]',
        '"Radionuclide Imaging"[MeSH]',
        '"Nuclear Medicine"[tiab] AND "diagnosis"[tiab]',
        '"Fluorodeoxyglucose F18"[MeSH]',
    ],
}

# Flat list used by scraper_pubmed.py (kept for backward compatibility)
PUBMED_CT_QUERIES = PUBMED_QUERIES_BY_MODALITY["ct"]

# ── MedlinePlus ───────────────────────────────────────────────────────
MEDLINEPLUS_BASE = "https://medlineplus.gov"

# Seed URLs — covers CT, MRI, ultrasound, X-ray, nuclear imaging
MEDLINEPLUS_IMAGING_SEEDS = [

    # ── Topic overview pages ───────────────────────────────────────────
    "https://medlineplus.gov/ctscans.html",
    "https://medlineplus.gov/mri.html",
    "https://medlineplus.gov/xrays.html",
    "https://medlineplus.gov/ultrasound.html",
    "https://medlineplus.gov/nuclearmedicine.html",
    "https://medlineplus.gov/radiationexposure.html",

    # ── CT — general & body regions ───────────────────────────────────
    "https://medlineplus.gov/ency/article/003330.htm",   # CT scan — general
    "https://medlineplus.gov/ency/article/007328.htm",   # CT with contrast
    "https://medlineplus.gov/ency/article/007369.htm",   # Low-dose CT lung
    "https://medlineplus.gov/ency/article/003786.htm",   # Head CT
    "https://medlineplus.gov/ency/article/003788.htm",   # Chest CT
    "https://medlineplus.gov/ency/article/003789.htm",   # Abdominal CT
    "https://medlineplus.gov/ency/article/003338.htm",   # Spine CT
    "https://medlineplus.gov/ency/article/003794.htm",   # Orbit CT
    "https://medlineplus.gov/ency/article/003783.htm",   # Sinus CT
    "https://medlineplus.gov/ency/article/003785.htm",   # Neck CT
    "https://medlineplus.gov/ency/article/007375.htm",   # CT urography
    "https://medlineplus.gov/ency/article/007372.htm",   # Cardiac CT
    "https://medlineplus.gov/ency/article/007268.htm",   # CT angiography
    "https://medlineplus.gov/ency/article/003332.htm",   # CT-guided biopsy
    "https://medlineplus.gov/ency/article/007273.htm",   # Virtual colonoscopy
    "https://medlineplus.gov/ency/article/003787.htm",   # Pelvic CT
    "https://medlineplus.gov/ency/article/007158.htm",   # Arm CT
    "https://medlineplus.gov/ency/article/007159.htm",   # Leg CT
    "https://medlineplus.gov/ency/article/003784.htm",   # Shoulder CT
    "https://medlineplus.gov/ency/article/003793.htm",   # Knee CT
    "https://medlineplus.gov/ency/article/003781.htm",   # Lumbosacral spine CT
    "https://medlineplus.gov/ency/article/003780.htm",   # Cervical spine CT
    "https://medlineplus.gov/ency/article/003782.htm",   # Thoracic spine CT
    "https://medlineplus.gov/ency/article/007160.htm",   # CT angio — chest
    "https://medlineplus.gov/ency/article/007161.htm",   # CT angio — abdomen/pelvis
    "https://medlineplus.gov/ency/article/007162.htm",   # CT angio — head/neck
    "https://medlineplus.gov/ency/article/007163.htm",   # CT angio — arms/legs

    # ── MRI — general & body regions ──────────────────────────────────
    "https://medlineplus.gov/ency/article/003335.htm",   # MRI — general
    "https://medlineplus.gov/ency/article/003781.htm",   # Spine MRI (lumbar)
    "https://medlineplus.gov/ency/article/007220.htm",   # Cardiac MRI
    "https://medlineplus.gov/ency/article/007353.htm",   # MRI — brain
    "https://medlineplus.gov/ency/article/007270.htm",   # MRI — breast
    "https://medlineplus.gov/ency/article/007271.htm",   # MRA — head/neck
    "https://medlineplus.gov/ency/article/007272.htm",   # MRA — chest/abdomen
    "https://medlineplus.gov/ency/article/007447.htm",   # MRI — knee
    "https://medlineplus.gov/ency/article/007448.htm",   # MRI — shoulder

    # ── Ultrasound / Sonography ───────────────────────────────────────
    "https://medlineplus.gov/ency/article/003336.htm",   # Abdominal ultrasound
    "https://medlineplus.gov/ency/article/003341.htm",   # Echocardiogram
    "https://medlineplus.gov/ency/article/003377.htm",   # Obstetric ultrasound
    "https://medlineplus.gov/ency/article/003388.htm",   # Carotid duplex
    "https://medlineplus.gov/ency/article/003397.htm",   # Thyroid ultrasound
    "https://medlineplus.gov/ency/article/007382.htm",   # Breast ultrasound
    "https://medlineplus.gov/ency/article/007400.htm",   # Pelvic ultrasound
    "https://medlineplus.gov/ency/article/003339.htm",   # Renal ultrasound

    # ── X-ray / Radiography ───────────────────────────────────────────
    "https://medlineplus.gov/ency/article/003808.htm",   # Chest X-ray
    "https://medlineplus.gov/ency/article/003342.htm",   # Skull X-ray
    "https://medlineplus.gov/ency/article/003823.htm",   # Mammography
    "https://medlineplus.gov/ency/article/003337.htm",   # Abdominal X-ray
    "https://medlineplus.gov/ency/article/003343.htm",   # Bone X-ray
    "https://medlineplus.gov/ency/article/003825.htm",   # Bone density (DEXA)
    "https://medlineplus.gov/ency/article/007449.htm",   # Upper GI series

    # ── Nuclear Medicine / PET / SPECT ────────────────────────────────
    "https://medlineplus.gov/ency/article/003330.htm",   # Nuclear scan — general
    "https://medlineplus.gov/ency/article/007342.htm",   # PET scan
    "https://medlineplus.gov/ency/article/003351.htm",   # Bone scan
    "https://medlineplus.gov/ency/article/003682.htm",   # Thyroid scan
    "https://medlineplus.gov/ency/article/003354.htm",   # Lung scan (V/Q)

    # ── CT & other imaging in specific conditions ─────────────────────
    "https://medlineplus.gov/ency/article/000140.htm",   # Pulmonary embolism
    "https://medlineplus.gov/ency/article/000479.htm",   # Kidney stones
    "https://medlineplus.gov/ency/article/000256.htm",   # Appendicitis
    "https://medlineplus.gov/ency/article/000198.htm",   # Aortic aneurysm
    "https://medlineplus.gov/ency/article/007277.htm",   # Lung nodule
    "https://medlineplus.gov/ency/article/001079.htm",   # Lung cancer
    "https://medlineplus.gov/ency/article/000751.htm",   # Stroke
    "https://medlineplus.gov/ency/article/000783.htm",   # Brain tumor
    "https://medlineplus.gov/ency/article/000463.htm",   # Liver cancer
    "https://medlineplus.gov/ency/article/000246.htm",   # Pancreatic cancer
    "https://medlineplus.gov/ency/article/000380.htm",   # Colon cancer
    "https://medlineplus.gov/ency/article/000913.htm",   # Bone fracture
    "https://medlineplus.gov/ency/article/000498.htm",   # Diverticulitis

    # ── Radiation & contrast safety ───────────────────────────────────
    "https://medlineplus.gov/ency/article/007245.htm",   # Radiation sickness
    "https://medlineplus.gov/ency/article/000481.htm",   # Contrast nephropathy
]

# Kept for backward compatibility — points to the same list
MEDLINEPLUS_CT_SEEDS = MEDLINEPLUS_IMAGING_SEEDS

# ── Section headings to keep (MedlinePlus encyclopedia articles) ──────
MEDLINEPLUS_KEEP_SECTIONS = {
    "how the test is performed",
    "how to prepare for the test",
    "how the test will feel",
    "why the test is performed",
    "normal results",
    "what abnormal results mean",
    "risks",
    "considerations",
    "alternative names",
    "description",
    "what is it used for",
    "what happens during",
    "what are the risks",
    "overview",
    "introduction",
}

# Section headings to always discard
MEDLINEPLUS_SKIP_SECTIONS = {
    "references",
    "review date",
    "related medlineplus health topics",
    "find a doctor",
    "clinical trials",
    "journal articles",
    "national organizations",
    "other organizations",
    "learn more",
    "images",
    "go to",
}

# Reject articles whose title contains these strings (Spanish / non-English)
NON_ENGLISH_TITLE_MARKERS = [
    "tomografía", "tomografia", "angiotomografía", "angiotomografia",
    "resonancia", "gammagrafía", "gammagrafia", "cistografía", "cistografia",
    "procedimientos", "dispositivo", "reparación", "reparacion",
    "marcapasos", "cardíaco", "cardiaco", "columna", "torácica", "toracica",
    "corazón", "corazon", "hombro", "rodilla", "pelvis",
    "tórax", "torax", "pecho", "cabeza", "cuello", "brazo", "pierna",
    "senos paranasales", "ángiotomografía",
    "tc torácica", "tc abdominal", "tc cerebral",
]
