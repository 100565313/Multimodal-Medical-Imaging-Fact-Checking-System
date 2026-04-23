"""
scraper_medlineplus.py — MedlinePlus imaging scraper implemented with Scrapy CrawlSpider.

Architecture:
  - Scrapy handles request scheduling, URL dedup, depth limiting, concurrency, politeness
  - BeautifulSoup DOM walking inside callbacks preserves h2/h3 section structure for chunking
  - Articles are written directly to JSONL in each callback (crash-safe, no intermediate file)
  - Modality is detected from URL and title; fallback is "general_imaging"

Twisted reactor note:
  Scrapy's Twisted reactor can only start once per Python process.
  collect_medlineplus() MUST be called before collect_pubmed() in collector.py.
"""

import threading

from bs4 import BeautifulSoup
from scrapy.crawler import CrawlerProcess
from scrapy.linkextractors import LinkExtractor
from scrapy.spiders import CrawlSpider, Rule

from config import (
    MEDLINEPLUS_CT_SEEDS,
    MEDLINEPLUS_SKIP_SECTIONS,
    NON_ENGLISH_TITLE_MARKERS,
    MAX_ARTICLES_MEDLINEPLUS,
    MIN_SECTION_WORDS,
    MIN_SECTIONS_NEEDED,
    MEDLINEPLUS_DEPTH_LIMIT,
    MEDLINEPLUS_CONCURRENT_REQUESTS,
    MEDLINEPLUS_USER_AGENT,
    MERGED_FILE,
)
from utils import (
    Article, log, clean_text, uid_from_url,
    save_article, load_existing_uids, is_valid_article,
)


# ── Modality detection ────────────────────────────────────────────────

_MODALITY_SIGNALS: dict[str, list[str]] = {
    "mri": [
        "mri", "magnetic resonance", "mra",
        "/007353", "/007220", "/007447", "/007448",
        "/007270", "/007271", "/007272",
        "/mri",
    ],
    "ultrasound": [
        "ultrasound", "sonograph", "echocardiogram",
        "/003336", "/003341", "/003377", "/003388", "/003397",
        "/007382", "/007400", "/003339",
        "/ultrasound",
    ],
    "xray": [
        "x-ray", "xray", "radiograph", "mammograph", "fluoroscop", "absorptiometry",
        "/003808", "/003342", "/003823", "/003337", "/003343", "/003825", "/007449",
        "/xrays",
    ],
    "nuclear": [
        "nuclear", "pet scan", "scintigraph", "bone scan", "spect",
        "/007342", "/003351", "/003682", "/003354",
        "/nuclearmedicine",
    ],
    "ct": [
        "ct scan", "computed tomography", "cat scan",
        "/003330", "/007328", "/007369", "/003786", "/003788", "/003789",
        "/003338", "/003794", "/003783", "/003785", "/007375", "/007372",
        "/007268", "/003332", "/007273", "/003787", "/007158", "/007159",
        "/003784", "/003793", "/003781", "/003780", "/003782",
        "/007160", "/007161", "/007162", "/007163",
        "/ctscans",
    ],
}


def detect_modality(url: str, title: str) -> str:
    """Return modality label from URL and title; falls back to 'general_imaging'."""
    combined = (url + " " + title).lower()
    for modality, signals in _MODALITY_SIGNALS.items():
        if any(sig in combined for sig in signals):
            return modality
    return "general_imaging"


# ── Language filter ───────────────────────────────────────────────────

def is_english(title: str, url: str) -> bool:
    if "spanish" in url.lower():
        return False
    title_lower = title.lower()
    for marker in NON_ENGLISH_TITLE_MARKERS:
        if marker.lower() in title_lower:
            return False
    return True


# ── Section extraction ────────────────────────────────────────────────

def extract_sections(content_div, url: str) -> list[dict]:
    """
    Walk the DOM and group paragraphs under their nearest h2/h3 heading.
    Returns list of {"heading": str, "text": str} dicts.
    Sections with fewer than MIN_SECTION_WORDS words are dropped.
    Sections whose heading matches MEDLINEPLUS_SKIP_SECTIONS are dropped.
    """
    sections = []
    current_heading = "Overview"
    current_paragraphs: list[str] = []

    def flush() -> None:
        if not current_paragraphs:
            return
        if any(skip in current_heading.lower() for skip in MEDLINEPLUS_SKIP_SECTIONS):
            return
        text = clean_text(" ".join(current_paragraphs))
        if len(text.split()) >= MIN_SECTION_WORDS:
            sections.append({"heading": current_heading, "text": text})

    for tag in content_div.find_all(["h2", "h3", "p", "li"], recursive=True):
        if tag.name in ("h2", "h3"):
            flush()
            current_heading = tag.get_text(strip=True)
            current_paragraphs = []
        elif tag.name in ("p", "li"):
            text = tag.get_text(separator=" ", strip=True)
            if len(text.split()) >= 4:
                current_paragraphs.append(text)

    flush()
    return sections


# ── Scrapy Spider ─────────────────────────────────────────────────────

class MedlinePlusSpider(CrawlSpider):
    name = "medlineplus_imaging"
    allowed_domains = ["medlineplus.gov"]
    start_urls = [u.rstrip("/") for u in MEDLINEPLUS_CT_SEEDS]

    rules = (
        Rule(
            LinkExtractor(
                allow=[r"/ency/article/\d+", r"/ency/patientinstructions/\d+"],
                deny=[r"/es/", r"spanish", r"/search"],
            ),
            callback="parse_article",
            follow=True,
        ),
        Rule(
            LinkExtractor(
                allow=[r"/medlineplus/[a-z]+\.html$"],
                deny=[r"/es/", r"spanish", r"/search"],
            ),
            callback="parse_topic",
            follow=False,
        ),
    )

    custom_settings = {
        "DEPTH_LIMIT":         MEDLINEPLUS_DEPTH_LIMIT,
        "CONCURRENT_REQUESTS": MEDLINEPLUS_CONCURRENT_REQUESTS,
        "DOWNLOAD_DELAY":      0.4,
        "ROBOTSTXT_OBEY":      False,
        "USER_AGENT":          MEDLINEPLUS_USER_AGENT,
        "LOG_LEVEL":           "WARNING",
    }

    def __init__(self, max_articles=MAX_ARTICLES_MEDLINEPLUS, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_articles  = int(max_articles)
        self.existing_uids = load_existing_uids(MERGED_FILE)
        self.saved_count   = 0
        self._lock         = threading.Lock()

    def parse_article(self, response):
        if self.saved_count >= self.max_articles:
            return

        soup = BeautifulSoup(response.text, "html.parser")
        url  = response.url

        title_tag = soup.find("h1", class_="with-also") or soup.find("h1")
        title = title_tag.get_text(strip=True) if title_tag else ""

        if not title or len(title) < 5:
            return
        if not is_english(title, url):
            return

        content = (
            soup.find("div", id="ency-content") or
            soup.find("article") or
            soup.find("main")
        )
        if not content:
            return

        for noise in content.find_all(["nav", "aside", "script", "style", "footer"]):
            noise.decompose()

        sections = extract_sections(content, url)
        if len(sections) < MIN_SECTIONS_NEEDED:
            return

        article = Article(
            uid=uid_from_url(url, "mpl"),
            source="medlineplus",
            url=url,
            title=title,
            sections=sections,
            modality=detect_modality(url, title),
        )

        valid, _ = is_valid_article(article, "medlineplus")
        if valid:
            self._save_article(article)

    def parse_topic(self, response):
        if self.saved_count >= self.max_articles:
            return

        soup = BeautifulSoup(response.text, "html.parser")
        url  = response.url

        title_tag = soup.find("h1")
        title = title_tag.get_text(strip=True) if title_tag else ""
        if not title or not is_english(title, url):
            return

        summary = (
            soup.find("div", class_="topic-summary") or
            soup.find("div", id="topic-summary") or
            soup.find("section", class_="topic-body")
        )
        paragraphs: list[str] = []
        if summary:
            for p in summary.find_all("p"):
                t = p.get_text(separator=" ", strip=True)
                if len(t.split()) >= 4:
                    paragraphs.append(t)

        if not paragraphs:
            return

        text = clean_text(" ".join(paragraphs))
        if len(text.split()) < 30:
            return

        article = Article(
            uid=uid_from_url(url, "mpl_topic"),
            source="medlineplus",
            url=url,
            title=title,
            sections=[{"heading": "Overview", "text": text}],
            modality=detect_modality(url, title),
        )

        valid, _ = is_valid_article(article, "medlineplus")
        if valid:
            self._save_article(article)

    def _save_article(self, article: Article) -> None:
        with self._lock:
            if self.saved_count >= self.max_articles:
                return
            if article.uid in self.existing_uids:
                return
            save_article(article, MERGED_FILE)
            self.existing_uids.add(article.uid)
            self.saved_count += 1
            log.info(
                f"[{self.saved_count:>3}/{self.max_articles}] MedlinePlus "
                f"({article.word_count():>5} words) [{article.modality}] "
                f"{article.title[:55]}"
            )


# ── Entry point for collector.py ──────────────────────────────────────

def collect_medlineplus(max_articles: int = MAX_ARTICLES_MEDLINEPLUS) -> list:
    """
    Run MedlinePlusSpider via CrawlerProcess.
    Returns a list whose length equals the number of new articles saved
    (collector.py uses only len() on the return value).

    IMPORTANT: Scrapy's Twisted reactor can only start once per Python process.
    Always call this before collect_pubmed() in collector.py.
    """
    log.info(f"=== MedlinePlus collector — target: {max_articles} articles ===")
    log.info(f"Seeds: {len(MEDLINEPLUS_CT_SEEDS)} URLs")

    process = CrawlerProcess(settings={})
    crawler = process.create_crawler(MedlinePlusSpider)
    process.crawl(crawler, max_articles=max_articles)
    process.start()  # blocks until the spider finishes

    saved = crawler.spider.saved_count if crawler.spider else 0
    log.info(f"MedlinePlus done: {saved} articles saved")
    return [None] * saved
