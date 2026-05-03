"""
scrapy_medline.py — MedlinePlus crawler for multimodal medical imaging.
"""

import hashlib
import json
from urllib.parse import urlparse
import re
import scrapy
from bs4 import BeautifulSoup
from scrapy.linkextractors import LinkExtractor
from scrapy.spiders import CrawlSpider, Rule

from config import (
    MAX_ARTICLES_MEDLINEPLUS_BY_MODALITY,
    MEDLINEPLUS_IMAGING_SEEDS,
    MEDLINEPLUS_SKIP_SECTIONS,
    MIN_SECTION_WORDS,
    MIN_SECTIONS_NEEDED,
    MERGED_FILE,
    NON_ENGLISH_TITLE_MARKERS,
)
from utils import clean_text, is_valid_article, load_existing_uids, Article

GLOBAL_SKIP_SECTIONS = {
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

    # extra noise sections
    "start here",
    "related issues",
    "specifics",
    "videos and tutorials",
    "reference desk",
    "find an expert",
    "patient handouts",
    "children",
    "women",
    "resources",
    "related topics",
    "diagnosis and tests",
    "prevention and risk factors",
}

MODALITY_SKIP_SECTIONS = {
    "ct": {
        "genetics",
        "statistics and research",
    },
    "mri": {
        "genetics",
        "statistics and research",
    },
    "ultrasound": {
        "genetics",
        "statistics and research",
    },
    "xray": {
        "genetics",
        "statistics and research",
    },
    "nuclear": {
        "genetics",
        "statistics and research",
    },
}

LANGUAGE_OR_INDEX_TITLE_MARKERS = {
    "health information in multiple languages",
    "languages",
    "medlineplus",
}

MODALITY_KEYWORDS = {
    "ct": [
        "computed tomography", "ct scan", "ct scans", "cat scan",
        "cat scans", "ct angiography", "low-dose ct",
    ],
    "mri": [
        "magnetic resonance imaging", "mri", "mri scan", "mri scans",
        "magnetic resonance angiography", "gadolinium",
    ],
    "ultrasound": [
        "ultrasound", "ultrasonography", "sonography", "sonogram",
        "doppler ultrasound", "echocardiogram", "echocardiography",
    ],
    "xray": [
        "x-ray", "x-rays", "x ray", "xray", "radiography",
        "radiograph", "mammography", "fluoroscopy", "bone density",
    ],
    "nuclear": [
        "nuclear medicine", "pet scan", "pet scans", "pet/ct",
        "spect", "scintigraphy", "radionuclide", "bone scan",
        "radioactive tracer", "positron emission tomography",
    ],
}

def keyword_in_text(keyword: str, text: str) -> bool:
    """
    Robust keyword matching.
    Avoids false positives such as:
    - 'spect' matching 'spectrum'
    - 'pet' matching 'competing' or unrelated substrings
    """
    keyword = keyword.lower().strip()
    text = text.lower()

    # Acronyms need strict word boundaries
    if keyword in {"ct", "mri", "pet", "spect", "cbct"}:
        return re.search(rf"\b{re.escape(keyword)}\b", text) is not None

    # Multi-word terms / normal phrases
    return re.search(rf"\b{re.escape(keyword)}\b", text) is not None

MAX_ARTICLES = sum(MAX_ARTICLES_MEDLINEPLUS_BY_MODALITY.values())

def is_english(title: str, url: str) -> bool:
    title_lower = title.lower()

    if "spanish" in url.lower() or "/spanish/" in url.lower():
        return False

    for marker in NON_ENGLISH_TITLE_MARKERS:
        if marker.lower() in title_lower:
            return False

    return True


def detect_modality_from_url_or_title(url: str, title: str) -> str | None:
    """
    Strong modality detection based on URL/title.

    This is applied before full-text keyword scoring because some articles
    mention several modalities. For example, an Ultrasound page may mention CT
    in comparisons, but its real modality is ultrasound.
    """
    text = f"{url} {title}".lower()

    strong_rules = {
        "ultrasound": [
            "ultrasound",
            "ultrasonography",
            "sonogram",
            "echocardiogram",
            "echocardiography",
        ],
        "mri": [
            "mri",
            "magnetic resonance",
        ],
        "ct": [
            "ct scan",
            "ct scans",
            "computed tomography",
            "cat scan",
            "cat scans",
        ],
        "xray": [
            "x-ray",
            "x-rays",
            "x ray",
            "xray",
            "xrays",
            "radiography",
            "radiograph",
            "mammography",
            "fluoroscopy",
            "bone density",
        ],
        "nuclear": [
            "nuclear medicine",
            "pet scan",
            "pet scans",
            "pet/ct",
            "spect",
            "scintigraphy",
            "radionuclide",
            "bone scan",
            "radioactive tracer",
            "positron emission tomography",
        ],
    }

    for modality, keywords in strong_rules.items():
        if any(keyword_in_text(keyword, text) for keyword in keywords):
            return modality
        
    return None


def detect_modality(title: str, sections: list[dict], url: str = "") -> str | None:
    """
    Detect modality in two steps:
    1. Strong URL/title rules.
    2. Keyword scoring over full article text.
    """
    strong = detect_modality_from_url_or_title(url, title)

    if strong is not None:
        return strong

    text = " ".join(
        [title]
        + [s.get("heading", "") for s in sections]
        + [s.get("text", "") for s in sections]
    ).lower()

    scores = {
        modality: sum(1 for keyword in keywords if keyword_in_text(keyword, text))
        for modality, keywords in MODALITY_KEYWORDS.items()
    }

    best = max(scores, key=scores.get)

    return best if scores[best] > 0 else None

def should_skip_section(heading: str, modality: str | None = None) -> bool:
    """
    Skip navigational/list-like sections that add retrieval noise.
    Uses global skip rules plus optional modality-specific rules.
    """
    h = (heading or "").strip().lower()

    if not h:
        return True

    if any(skip in h for skip in GLOBAL_SKIP_SECTIONS):
        return True

    if modality:
        for skip in MODALITY_SKIP_SECTIONS.get(modality, set()):
            if skip in h:
                return True

    return False


def looks_like_language_or_index_page(title: str, url: str) -> bool:
    """
    Reject MedlinePlus index, navigation, language, and directory pages.
    These pages contain many links but weak/no medical evidence.
    """
    t = (title or "").strip().lower()
    u = (url or "").lower()

    bad_url_patterns = [
        "/languages/",
        "all_healthtopics",
        "healthtopics_",
        "organizations",
        "healthchecktools",
        "diagnostictests.html",
        "encyclopedia.html",
    ]

    if any(pattern in u for pattern in bad_url_patterns):
        return True

    bad_titles_exact = {
        "organizations",
        "health check tools",
        "diagnostic tests",
        "all health topics",
        "children and teenagers",
        "substance use and disorders",
        "mental health and behavior",
    }

    if t in bad_titles_exact:
        return True

    if t.startswith("health topics:"):
        return True

    if "health information in multiple languages" in t:
        return True

    return False


def modality_keyword_hits(title: str, sections: list[dict], modality: str) -> dict:
    """
    Count where modality keywords appear.
    This distinguishes an imaging-focused article from a general disease article
    that only mentions CT/MRI/X-ray once.
    """
    keywords = MODALITY_KEYWORDS.get(modality, [])

    title_text = (title or "").lower()
    heading_text = " ".join(s.get("heading", "") for s in sections).lower()
    body_text = " ".join(s.get("text", "") for s in sections).lower()
    early_text = " ".join(s.get("text", "") for s in sections[:2]).lower()

    def count_hits(text: str) -> int:
        return sum(1 for kw in keywords if kw in text)

    return {
        "title": count_hits(title_text),
        "headings": count_hits(heading_text),
        "early_text": count_hits(early_text),
        "body": count_hits(body_text),
    }


def is_imaging_focused_article(title: str, sections: list[dict], modality: str) -> bool:
    """
    Keep articles where imaging is central enough to be useful evidence.
    Reject generic disease/index pages where modality appears incidentally.
    """
    hits = modality_keyword_hits(title, sections, modality)

    title_lower = (title or "").lower().strip()

    # Always reject obvious non-imaging generic/index topics
    generic_bad_titles = {
        "birth defects",
        "alport syndrome",
        "urine protein dipstick test",
        "myoglobin urine test",
        "hcg in urine",
        "glucose urine test",
        "heart murmurs",
        "physical activity",
        "grief",
        "substance use and disorders",
        "mental health and behavior",
        "children and teenagers",
        "organizations",
        "health check tools",
    }

    if title_lower in generic_bad_titles:
        return False

    if title_lower.startswith("health topics:"):
        return False

    # Strong evidence: modality appears in title or headings
    if hits["title"] >= 1:
        return True

    if hits["headings"] >= 1:
        return True

    # Accept well-known imaging/procedure pages even if keyword appears in body
    imaging_procedure_titles = {
        "voiding cystourethrogram",
        "venogram",
        "upper gi and small bowel series",
        "renal venogram",
        "retrograde cystography",
        "lymphangiogram",
        "dental x-rays",
        "barium enema",
        "enteroclysis",
        "cardiac catheterization",
        "echocardiogram",
        "intracardiac electrophysiology study (eps)",
        "cerebral angiography",
        "stable angina",
        "heart failure - tests",
    }

    if title_lower in imaging_procedure_titles:
        return True

    # Medium evidence: modality appears early and repeatedly in the body
    if hits["early_text"] >= 1 and hits["body"] >= 2:
        return True

    # Nuclear-specific relaxation, but only if article is clinically/imaging related
    if modality == "nuclear":
        nuclear_allowed_context = [
            "scan",
            "imaging",
            "medicine",
            "radiation",
            "heart",
            "thyroid",
            "cancer",
            "pet",
            "spect",
            "bone",
        ]

        article_text = " ".join(
            [title_lower]
            + [s.get("heading", "").lower() for s in sections]
            + [s.get("text", "").lower() for s in sections]
        )

        if hits["body"] >= 1 and any(term in article_text for term in nuclear_allowed_context):
            return True

    return False


def filter_sections_for_modality(sections: list[dict], modality: str) -> list[dict]:
    """
    Remove global and modality-specific noisy sections after modality is known.
    """
    filtered = []

    for section in sections:
        heading = section.get("heading", "")
        text = section.get("text", "")

        if should_skip_section(heading, modality):
            continue

        if len(text.split()) < MIN_SECTION_WORDS:
            continue

        filtered.append(section)

    return filtered


def extract_sections_from_html(html: str) -> tuple[str, list[dict]]:
    soup = BeautifulSoup(html, "html.parser")

    title_tag = soup.find("h1", class_="with-also") or soup.find("h1")
    title = title_tag.get_text(separator=" ", strip=True) if title_tag else ""

    content = (
        soup.find("div", id="ency-content")
        or soup.find("article")
        or soup.find("main")
    )

    if not content:
        return title, []

    for tag in content.find_all(["nav", "aside", "script", "style", "footer"]):
        tag.decompose()

    sections = []
    current_heading = "Overview"
    current_paragraphs = []

    def flush():
        nonlocal current_heading, current_paragraphs

        if not current_paragraphs:
            return

        # Skip noisy/navigation sections
        if should_skip_section(current_heading):
            current_paragraphs = []
            return

        text = clean_text(" ".join(current_paragraphs))

        if len(text.split()) >= MIN_SECTION_WORDS:
            sections.append({
                "heading": current_heading,
                "text": text,
            })

        current_paragraphs = []

    for tag in content.find_all(["h2", "h3", "p", "li"], recursive=True):
        if tag.name in ("h2", "h3"):
            flush()
            current_heading = tag.get_text(separator=" ", strip=True) or "Overview"
            current_paragraphs = []

        elif tag.name in ("p", "li"):
            text = tag.get_text(separator=" ", strip=True)
            if len(text.split()) >= 4:
                current_paragraphs.append(text)

    flush()

    if not sections:
        paragraphs = []

        for p in content.find_all("p"):
            text = p.get_text(separator=" ", strip=True)
            if len(text.split()) >= 4:
                paragraphs.append(text)

        text = clean_text(" ".join(paragraphs))

        if len(text.split()) >= MIN_SECTION_WORDS:
            sections.append({
                "heading": "Overview",
                "text": text,
            })

    return title, sections


class MedlinePlusSpider(CrawlSpider):
    name = "medlineplus"
    allowed_domains = ["medlineplus.gov"]
    start_urls = MEDLINEPLUS_IMAGING_SEEDS

    rules = (
        Rule(
            LinkExtractor(
                allow_domains=["medlineplus.gov"],
                allow=[
                    r"/ency/article/",
                    r"/ency/patientinstructions/",
                    r"\.html$",
                ],
                deny=[
                    r"/spanish/",
                    r"/search/",
                    r"/encyclopedia\.html",
                    r"/druginfo/",
                ],
            ),
            callback="parse_article",
            follow=True,
        ),
    )

    custom_settings = {
        "DEPTH_LIMIT": 3,
        "DEPTH_PRIORITY": 1,
        "CONCURRENT_REQUESTS": 8,
        "CLOSESPIDER_ITEMCOUNT": MAX_ARTICLES,
        "ROBOTSTXT_OBEY": False,
        "USER_AGENT": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/120 Safari/537.36"
        ),
        "LOG_LEVEL": "WARNING",
    }

    @classmethod
    def from_crawler(cls, crawler):
        spider = super().from_crawler(crawler)

        spider.existing_uids = load_existing_uids(MERGED_FILE)
        spider.saved_uids = set()
        spider.modality_counts = {
            modality: 0
            for modality in MAX_ARTICLES_MEDLINEPLUS_BY_MODALITY
        }

        crawler.signals.connect(
            spider.spider_closed,
            signal=scrapy.signals.spider_closed,
        )

        return spider

    def spider_closed(self, spider):
        print("\nMedlinePlus scraping finished.")
        print("Counts by modality:")

        for modality, count in self.modality_counts.items():
            print(f"  {modality:<12} {count}")

    def parse_article(self, response):
        url = response.url.rstrip("/")

        if "/spanish/" in url.lower():
            return

        parsed = urlparse(url)

        if "medlineplus.gov" not in parsed.netloc:
            return

        uid = f"mpl_{hashlib.md5(url.encode()).hexdigest()[:12]}"

        if uid in self.existing_uids or uid in self.saved_uids:
            return

        title, sections = extract_sections_from_html(response.text)

        if looks_like_language_or_index_page(title, url):
            return

        if not title or len(title.strip()) < 5:
            return

        if not is_english(title, url):
            return

        if len(sections) < MIN_SECTIONS_NEEDED:
            return

        modality = detect_modality(title, sections, url)

        if modality is None:
            return

        sections = filter_sections_for_modality(sections, modality)

        if len(sections) < MIN_SECTIONS_NEEDED:
            return

        if not is_imaging_focused_article(title, sections, modality):
            return

        if modality not in MAX_ARTICLES_MEDLINEPLUS_BY_MODALITY:
            return

        if self.modality_counts[modality] >= MAX_ARTICLES_MEDLINEPLUS_BY_MODALITY[modality]:
            return

        article = Article(
            uid=uid,
            source="medlineplus",
            url=url,
            title=title.strip(),
            abstract="",
            sections=sections,
            modality=modality,
            pmid="",
            mesh_terms=[],
            authors=[],
            journal="",
            pub_year="",
            query_used="",
        )

        valid, _ = is_valid_article(article, "medlineplus")

        if not valid:
            return

        MERGED_FILE.parent.mkdir(parents=True, exist_ok=True)

        with open(MERGED_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(article.to_dict(), ensure_ascii=False) + "\n")

        self.saved_uids.add(uid)
        self.modality_counts[modality] += 1

        yield {
            "uid": uid,
            "title": title,
            "url": url,
            "modality": modality,
            "n_sections": len(sections),
            "word_count": article.word_count(),
        }