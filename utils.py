"""
utils.py — Shared infrastructure: logging, HTTP session, Article dataclass.

Used by both scrapers so all network + persistence logic lives in one place.
"""

import logging
import time
import json
import hashlib
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import (
    LOG_FILE, OUTPUT_DIR,
    SLEEP_BETWEEN_REQUESTS, SLEEP_ON_ERROR, MAX_RETRIES,
    MIN_TITLE_CHARS, MIN_ARTICLE_WORDS,
)


# ── Logging ───────────────────────────────────────────────────────────

def setup_logger(name: str = "corpus") -> logging.Logger:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                             datefmt="%H:%M:%S")
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    fh = logging.FileHandler(LOG_FILE, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


log = setup_logger()


# ── HTTP session with retry + backoff ─────────────────────────────────

def make_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=MAX_RETRIES,
        backoff_factor=2,                          # 2s, 4s, 8s
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({
        "User-Agent": (
            "CTCorpusCollector/2.0 "
            "(Academic research, UC3M NLP course; "
            "contact: research@example.edu)"
        ),
        "Accept": "application/json, application/xml, text/html, */*",
        "Accept-Charset": "utf-8",
    })
    return session


def safe_get(
    session: requests.Session,
    url: str,
    params: dict = None,
    timeout: int = 20,
) -> Optional[requests.Response]:
    """GET with rate limiting, encoding fix, and error handling."""
    time.sleep(SLEEP_BETWEEN_REQUESTS)
    try:
        r = session.get(url, params=params, timeout=timeout)
        # Always force UTF-8 — fixes MedlinePlus encoding issues
        r.encoding = "utf-8"

        if r.status_code == 200:
            if not r.text.strip():
                log.warning(f"Empty response body: {url[:70]}")
                return None
            log.debug(f"OK  {r.url[:90]}")
            return r
        elif r.status_code == 429:
            wait = int(r.headers.get("Retry-After", SLEEP_ON_ERROR * 3))
            log.warning(f"429 Rate limited. Waiting {wait}s → {url[:60]}")
            time.sleep(wait)
            return safe_get(session, url, params, timeout)
        else:
            log.warning(f"HTTP {r.status_code} → {url[:70]}")
            time.sleep(SLEEP_ON_ERROR)
            return None
    except requests.exceptions.Timeout:
        log.error(f"Timeout → {url[:60]}")
        return None
    except requests.exceptions.ConnectionError as e:
        log.error(f"ConnectionError → {url[:60]}: {e}")
        time.sleep(SLEEP_ON_ERROR)
        return None
    except Exception as e:
        log.error(f"Unexpected error → {url[:60]}: {e}")
        return None


# ── Article dataclass ─────────────────────────────────────────────────

@dataclass
class Article:
    uid:        str                                      # unique ID
    source:     str                                      # "medlineplus" | "pubmed"
    url:        str                                      # canonical URL
    title:      str       = ""
    abstract:   str       = ""                           # PubMed
    sections:   list      = field(default_factory=list)  # MedlinePlus
    modality:   str       = "ct"
    pmid:       str       = ""
    mesh_terms: list      = field(default_factory=list)
    authors:    list      = field(default_factory=list)  # PubMed
    journal:    str       = ""                           # PubMed
    pub_year:   str       = ""                           # PubMed
    query_used: str       = ""

    def full_text(self) -> str:
        """Combined text for embedding. Works for both sources."""
        if self.sections:
            parts = [self.title]
            for s in self.sections:
                h = s.get("heading", "")
                t = s.get("text", "")
                if h:
                    parts.append(f"[{h}]")
                if t:
                    parts.append(t)
            return "\n\n".join(p for p in parts if p.strip())
        return f"{self.title}\n\n{self.abstract}".strip()

    def word_count(self) -> int:
        return len(self.full_text().split())

    def to_dict(self) -> dict:
        return asdict(self)


# ── Content validation ────────────────────────────────────────────────

def is_valid_article(article: Article, source: str) -> tuple[bool, str]:
    """
    Multi-layer content guard. Returns (is_valid, reason_if_rejected).

    Checks applied:
      1. Title exists and is long enough
      2. Has actual text content:
           pubmed     → abstract OR full-text sections (PMC open-access)
           medlineplus → at least one non-empty section
      3. Total word count meets minimum threshold
    """
    # Guard 1 — title
    if not article.title or len(article.title.strip()) < MIN_TITLE_CHARS:
        return False, f"Title too short: '{article.title}'"

    # Guard 2 — content presence
    if source == "pubmed":
        has_abstract = bool(article.abstract and article.abstract.strip())
        has_sections = bool(article.sections)
        if not has_abstract and not has_sections:
            return False, "No abstract and no PMC full-text sections"
    elif source == "medlineplus":
        valid_sections = [
            s for s in article.sections
            if s.get("text", "").strip()
        ]
        if not valid_sections:
            return False, "No valid sections"

    # Guard 3 — minimum word count
    wc = article.word_count()
    if wc < MIN_ARTICLE_WORDS:
        return False, f"Too short: {wc} words (min {MIN_ARTICLE_WORDS})"

    return True, ""


# ── Text cleaning ─────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Normalise whitespace and remove junk lines.
    Preserves medical notation: %, mg/dL, mmHg, ratios, etc.
    """
    import re
    if not text:
        return ""
    text = re.sub(r"[ \t]+", " ", text)        # collapse spaces
    text = re.sub(r"\n{3,}", "\n\n", text)      # max 2 consecutive newlines
    # Drop lines that are pure noise (fewer than 4 words)
    lines = [
        line.strip() for line in text.splitlines()
        if len(line.split()) >= 4
    ]
    return "\n".join(lines).strip()


def uid_from_url(url: str, prefix: str = "mpl") -> str:
    return f"{prefix}_{hashlib.md5(url.encode()).hexdigest()[:12]}"


# ── Incremental JSONL persistence ─────────────────────────────────────

def save_article(article: Article, filepath: Path) -> None:
    """Append one article to the JSONL file. Thread-safe for single process."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(json.dumps(article.to_dict(), ensure_ascii=False) + "\n")


def load_existing_uids(filepath: Path) -> set:
    """Load already-saved UIDs to skip duplicates across runs."""
    if not filepath.exists():
        return set()
    uids = set()
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            try:
                uids.add(json.loads(line.strip())["uid"])
            except (json.JSONDecodeError, KeyError):
                continue
    log.info(f"Loaded {len(uids)} existing UIDs from {filepath.name}")
    return uids


def count_articles(filepath: Path) -> int:
    if not filepath.exists():
        return 0
    with open(filepath, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())
