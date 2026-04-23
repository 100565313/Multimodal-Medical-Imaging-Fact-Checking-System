"""
config.py — Central configuration for the CT corpus collector.

All parameters live here. Changing something here propagates everywhere.
"""

from pathlib import Path

# ── Output paths ──────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent
OUTPUT_DIR  = BASE_DIR / "output"
MERGED_FILE = OUTPUT_DIR / "corpus_ct.jsonl"   # one JSON doc per line
LOG_FILE    = OUTPUT_DIR / "collector.log"

# ── Collection limits ─────────────────────────────────────────────────
MAX_ARTICLES_MEDLINEPLUS = 200
MAX_ARTICLES_PUBMED      = 600

# ── Quality filters (empty content guards) ────────────────────────────
MIN_ABSTRACT_WORDS   = 30    # PubMed abstracts shorter than this are skipped
MIN_SECTION_WORDS    = 8     # MedlinePlus sections shorter than this are dropped
MIN_ARTICLE_WORDS    = 40    # whole article must have at least this many words
MIN_SECTIONS_NEEDED  = 1     # MedlinePlus article must have at least N valid sections
MIN_TITLE_CHARS      = 5     # titles shorter than this are dropped

# ── Rate limiting ─────────────────────────────────────────────────────
SLEEP_BETWEEN_REQUESTS = 0.4   # seconds between requests (~2.5 req/s, NIH asks ≤3)
SLEEP_ON_ERROR         = 5.0   # seconds to wait after an HTTP error
MAX_RETRIES            = 3     # retries before giving up on a URL

# ── PubMed E-utilities API ────────────────────────────────────────────
# Official NCBI API — always available, no authentication needed
# Docs: https://www.ncbi.nlm.nih.gov/books/NBK25499/
PUBMED_BASE   = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
PUBMED_SEARCH = f"{PUBMED_BASE}/esearch.fcgi"
PUBMED_FETCH  = f"{PUBMED_BASE}/efetch.fcgi"
PUBMED_BATCH  = 100     # records per EFetch call (NCBI recommends ≤200)
PUBMED_EMAIL  = "research@example.edu"   # good practice — NCBI can contact you
PUBMED_TOOL   = "CTCorpusCollector"

# CT-specific PubMed queries using MeSH terms + free text for maximum coverage.
# Format: "term[field]" — [MeSH] = controlled vocabulary, [tiab] = title/abstract
PUBMED_CT_QUERIES = [
    # Core CT procedure — MeSH controlled vocabulary
    '"Tomography, X-Ray Computed"[MeSH]',
    # CT by body region
    '"Tomography, X-Ray Computed"[MeSH] AND "Head"[MeSH]',
    '"Tomography, X-Ray Computed"[MeSH] AND "Thorax"[MeSH]',
    '"Tomography, X-Ray Computed"[MeSH] AND "Abdomen"[MeSH]',
    '"Tomography, X-Ray Computed"[MeSH] AND "Spine"[MeSH]',
    # CT techniques
    '"Angiography, CT"[tiab] OR "CT angiography"[tiab]',
    '"Dual Energy CT"[tiab] OR "Dual-Energy Computed Tomography"[MeSH]',
    '"CT perfusion"[tiab] OR "Perfusion CT"[tiab]',
    '"Low-dose CT"[tiab] OR "Low dose computed tomography"[tiab]',
    # Clinical applications
    '"Tomography, X-Ray Computed"[MeSH] AND "Pulmonary Embolism"[MeSH]',
    '"Tomography, X-Ray Computed"[MeSH] AND "Lung Neoplasms"[MeSH]',
    '"Tomography, X-Ray Computed"[MeSH] AND "Coronary Artery Disease"[MeSH]',
    '"Tomography, X-Ray Computed"[MeSH] AND "Stroke"[MeSH]',
    '"Tomography, X-Ray Computed"[MeSH] AND "Kidney Calculi"[MeSH]',
    '"Tomography, X-Ray Computed"[MeSH] AND "Colonic Neoplasms"[MeSH]',
    # Safety and protocol
    '"Radiation Dosage"[MeSH] AND "Tomography, X-Ray Computed"[MeSH]',
    '"CT guided biopsy"[tiab] OR "computed tomography guided biopsy"[tiab]',
    '"Contrast Media"[MeSH] AND "Tomography, X-Ray Computed"[MeSH]',
    # Pediatric / special populations
    '"Tomography, X-Ray Computed"[MeSH] AND "Child"[MeSH]',
    '"Tomography, X-Ray Computed"[MeSH] AND "Emergency Medicine"[MeSH]',
]

# ── MedlinePlus ───────────────────────────────────────────────────────
MEDLINEPLUS_BASE = "https://medlineplus.gov"

# Seed URLs — English-only (/ency/ articles)
MEDLINEPLUS_CT_SEEDS = [
    # ── Core CT pages ──────────────────────────────────────────────
    "https://medlineplus.gov/ctscans.html",
    "https://medlineplus.gov/ency/article/003330.htm",   # CT scan — general
    "https://medlineplus.gov/ency/article/007328.htm",   # CT with contrast dye
    "https://medlineplus.gov/ency/article/007369.htm",   # Low-dose CT lung

    # ── CT by body region ──────────────────────────────────────────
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
    "https://medlineplus.gov/ency/article/007273.htm",   # Virtual colonoscopy (CT)

    # ── Specific CT scans by anatomy ───────────────────────────────
    "https://medlineplus.gov/ency/article/003787.htm",   # Pelvic CT
    "https://medlineplus.gov/ency/article/007158.htm",   # Arm CT
    "https://medlineplus.gov/ency/article/007159.htm",   # Leg CT
    "https://medlineplus.gov/ency/article/003784.htm",   # Shoulder CT
    "https://medlineplus.gov/ency/article/003793.htm",   # Knee CT
    "https://medlineplus.gov/ency/article/003781.htm",   # Lumbosacral spine CT
    "https://medlineplus.gov/ency/article/003780.htm",   # Cervical spine CT
    "https://medlineplus.gov/ency/article/003782.htm",   # Thoracic spine CT

    # ── CT angiography variants ────────────────────────────────────
    "https://medlineplus.gov/ency/article/007160.htm",   # CT angio — chest
    "https://medlineplus.gov/ency/article/007161.htm",   # CT angio — abdomen/pelvis
    "https://medlineplus.gov/ency/article/007162.htm",   # CT angio — head/neck
    "https://medlineplus.gov/ency/article/007163.htm",   # CT angio — arms/legs

    # ── CT in specific conditions ──────────────────────────────────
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
    "https://medlineplus.gov/ency/article/000491.htm",   # Bladder cancer
    "https://medlineplus.gov/ency/article/000362.htm",   # Prostate cancer
    "https://medlineplus.gov/ency/article/000913.htm",   # Bone fracture
    "https://medlineplus.gov/ency/article/000498.htm",   # Diverticulitis
    "https://medlineplus.gov/ency/article/000245.htm",   # Liver abscess

    # ── Radiation and contrast ─────────────────────────────────────
    "https://medlineplus.gov/radiationexposure.html",
    "https://medlineplus.gov/ency/article/007245.htm",   # Radiation sickness
    "https://medlineplus.gov/ency/article/000481.htm",   # Contrast nephropathy

    # ── Related imaging (for cross-referencing claims) ─────────────
    "https://medlineplus.gov/mri.html",
    "https://medlineplus.gov/xrays.html",
    "https://medlineplus.gov/ultrasound.html",
    "https://medlineplus.gov/nuclearmedicine.html",
]

# Section headings to keep (MedlinePlus encyclopedia articles)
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

# Reject articles whose title contains these strings (Spanish / non-English pages)
# MedlinePlus BFS will find Spanish versions — we filter them out
NON_ENGLISH_TITLE_MARKERS = [
    # Spanish medical terms that never appear in English MedlinePlus titles
    "tomografía", "tomografia", "angiotomografía", "angiotomografia",
    "resonancia", "gammagrafía", "gammagrafia", "cistografía", "cistografia",
    "procedimientos", "dispositivo", "reparación", "reparacion",
    "marcapasos", "cardíaco", "cardiaco", "columna", "torácica", "toracica",
    "corazón", "corazon", "hombro", "rodilla", "pelvis",
    "tórax", "torax", "pecho", "cabeza", "cuello", "brazo", "pierna",
    "senos paranasales", "ángiotomografía",
    # Catch "TC" as Spanish abbreviation when combined with Spanish word
    "tc torácica", "tc abdominal", "tc cerebral",
]
