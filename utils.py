"""
utils.py — Shared utilities for corpus creation.
"""

import hashlib
import json
import logging
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import (
    LOG_FILE,
    OUTPUT_DIR,
    SLEEP_BETWEEN_REQUESTS,
    SLEEP_ON_ERROR,
    MAX_RETRIES,
    MIN_TITLE_CHARS,
    MIN_ARTICLE_WORDS,
)


def setup_logger(name: str = "corpus") -> logging.Logger:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(formatter)
    logger.addHandler(console)

    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


log = setup_logger()


def make_session() -> requests.Session:
    session = requests.Session()

    retry = Retry(
        total=MAX_RETRIES,
        backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
        raise_on_status=False,
    )

    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    session.headers.update({
        "User-Agent": "MedicalImagingFactCheckerCorpus/1.0",
        "Accept": "application/json, application/xml, text/html, */*",
        "Accept-Charset": "utf-8",
    })

    return session


def safe_get(
    session: requests.Session,
    url: str,
    params: Optional[dict] = None,
    timeout: int = 20,
) -> Optional[requests.Response]:
    time.sleep(SLEEP_BETWEEN_REQUESTS)

    try:
        response = session.get(url, params=params, timeout=timeout)
        response.encoding = "utf-8"

        if response.status_code == 200 and response.text.strip():
            return response

        if response.status_code == 429:
            wait = int(response.headers.get("Retry-After", SLEEP_ON_ERROR * 3))
            log.warning(f"Rate limited. Waiting {wait}s: {url[:80]}")
            time.sleep(wait)
            return safe_get(session, url, params=params, timeout=timeout)

        log.warning(f"HTTP {response.status_code}: {url[:80]}")
        return None

    except Exception as exc:
        log.error(f"Request failed: {url[:80]} — {exc}")
        return None


def clean_text(text: str) -> str:
    if not text:
        return ""

    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def normalize_heading(heading: str) -> str:
    heading = heading or "ABSTRACT"
    heading = re.sub(r"\s+", " ", heading).strip()
    heading = heading.replace(".", "")
    return heading.upper()


def uid_from_url(url: str, prefix: str = "doc") -> str:
    return f"{prefix}_{hashlib.md5(url.encode()).hexdigest()[:12]}"


@dataclass
class Article:
    uid: str
    source: str
    url: str
    title: str = ""
    abstract: str = ""
    sections: list = field(default_factory=list)
    modality: str = "general"
    pmid: str = ""
    mesh_terms: list = field(default_factory=list)
    authors: list = field(default_factory=list)
    journal: str = ""
    pub_year: str = ""
    query_used: str = ""

    def ensure_sections(self) -> None:
        valid_sections = []

        for section in self.sections:
            text = clean_text(section.get("text", ""))
            if text:
                valid_sections.append({
                    "heading": section.get("heading", "CONTENT") or "CONTENT",
                    "text": text,
                })

        if valid_sections:
            self.sections = valid_sections
            return

        if self.abstract and self.abstract.strip():
            self.sections = [{
                "heading": "ABSTRACT",
                "text": clean_text(self.abstract),
            }]

    def full_text(self) -> str:
        self.ensure_sections()

        parts = [self.title]
        for section in self.sections:
            heading = section.get("heading", "")
            text = section.get("text", "")

            if heading:
                parts.append(f"[{heading}]")
            if text:
                parts.append(text)

        return "\n\n".join(p for p in parts if p and p.strip())

    def word_count(self) -> int:
        return len(self.full_text().split())

    def to_dict(self) -> dict:
        self.ensure_sections()
        data = asdict(self)

        data.setdefault("abstract", "")
        data.setdefault("sections", [])
        data.setdefault("mesh_terms", [])
        data.setdefault("authors", [])
        data.setdefault("pmid", "")
        data.setdefault("journal", "")
        data.setdefault("pub_year", "")
        data.setdefault("query_used", "")

        return data


def is_valid_article(article: Article, source: str = "") -> tuple[bool, str]:
    article.ensure_sections()

    if not article.title or len(article.title.strip()) < MIN_TITLE_CHARS:
        return False, "title too short"

    if not article.sections:
        return False, "no sections"

    if article.word_count() < MIN_ARTICLE_WORDS:
        return False, f"too short: {article.word_count()} words"

    return True, ""


def save_article(article: Article, filepath: Path) -> None:
    article.ensure_sections()
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, "a", encoding="utf-8") as f:
        f.write(json.dumps(article.to_dict(), ensure_ascii=False) + "\n")


def load_existing_uids(filepath: Path) -> set[str]:
    if not filepath.exists():
        return set()

    uids = set()
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            try:
                uids.add(json.loads(line)["uid"])
            except Exception:
                continue

    log.info(f"Loaded {len(uids)} existing UIDs from {filepath.name}")
    return uids


def count_articles(filepath: Path) -> int:
    if not filepath.exists():
        return 0

    with open(filepath, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())