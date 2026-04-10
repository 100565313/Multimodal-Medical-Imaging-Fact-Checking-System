"""
scraper_medlineplus.py — MedlinePlus CT article scraper (English only).

Fixes vs v1:
  - Forces UTF-8 encoding on every response (no more garbled Spanish titles)
  - Filters out Spanish-language pages discovered during BFS
  - Multi-layer empty-content guards at section, article, and save level
  - Cleaner section extraction with minimum word threshold per section
"""

from urllib.parse import urljoin, urldefrag, urlparse

from bs4 import BeautifulSoup

from config import (
    MEDLINEPLUS_BASE,
    MEDLINEPLUS_CT_SEEDS,
    MEDLINEPLUS_KEEP_SECTIONS,
    MEDLINEPLUS_SKIP_SECTIONS,
    NON_ENGLISH_TITLE_MARKERS,
    MAX_ARTICLES_MEDLINEPLUS,
    MIN_SECTION_WORDS,
    MIN_SECTIONS_NEEDED,
    MERGED_FILE,
)
from utils import (
    Article, log, make_session, safe_get,
    clean_text, uid_from_url,
    save_article, load_existing_uids, is_valid_article,
)


# ── Language filter ───────────────────────────────────────────────────

def is_english(title: str, url: str) -> bool:
    """
    Reject pages that are Spanish translations.
    MedlinePlus Spanish articles share the same /ency/article/ path
    but have Spanish titles and often include 'spanish' in their URL
    or contain accented characters typical of Spanish medical terms.
    """
    title_lower = title.lower()

    # URL-based detection
    if "spanish" in url.lower():
        return False

    # Title-based detection — Spanish medical terms
    for marker in NON_ENGLISH_TITLE_MARKERS:
        if marker.lower() in title_lower:
            return False

    return True


# ── Section extraction ────────────────────────────────────────────────

def extract_sections(content_div, url: str) -> list[dict]:
    """
    Walk the DOM and group paragraphs under their nearest heading.
    Returns list of {"heading": str, "text": str} dicts.

    Empty-content guards applied:
      - Sections with fewer than MIN_SECTION_WORDS words are dropped
      - Sections whose heading is in SKIP list are dropped
      - Headings with no following text are dropped
    """
    sections = []
    current_heading = "Overview"
    current_paragraphs = []

    def flush():
        """Flush accumulated paragraphs into a section if non-empty."""
        if not current_paragraphs:
            return
        heading_lower = current_heading.lower()

        # Skip navigational / non-medical sections
        if any(skip in heading_lower for skip in MEDLINEPLUS_SKIP_SECTIONS):
            return

        text = clean_text(" ".join(current_paragraphs))
        word_count = len(text.split())

        if word_count < MIN_SECTION_WORDS:
            log.debug(f"  Dropping short section '{current_heading}': {word_count} words")
            return

        sections.append({"heading": current_heading, "text": text})

    for tag in content_div.find_all(["h2", "h3", "p", "li"], recursive=True):
        if tag.name in ("h2", "h3"):
            flush()
            current_heading = tag.get_text(strip=True)
            current_paragraphs = []
        elif tag.name in ("p", "li"):
            # Skip very short fragments — dates, breadcrumbs, "Last reviewed:"
            text = tag.get_text(separator=" ", strip=True)
            if len(text.split()) >= 4:
                current_paragraphs.append(text)

    flush()  # don't forget the last section
    return sections


# ── Page parsers ──────────────────────────────────────────────────────

def parse_encyclopedia_article(html: str, url: str) -> Article | None:
    """Parse /ency/article/ pages — richest content."""
    soup = BeautifulSoup(html, "html.parser")

    # Title
    title_tag = soup.find("h1", class_="with-also") or soup.find("h1")
    title = title_tag.get_text(strip=True) if title_tag else ""

    # Empty guard: title
    if not title or len(title) < 5:
        log.debug(f"No valid title at {url}")
        return None

    # Language guard: reject Spanish pages
    if not is_english(title, url):
        log.debug(f"Skipping non-English: '{title}' ({url})")
        return None

    # Content div
    content = (
        soup.find("div", id="ency-content") or
        soup.find("article") or
        soup.find("main")
    )
    if not content:
        log.debug(f"No content div at {url}")
        return None

    # Remove navigation noise
    for tag in content.find_all(["nav", "aside", "script", "style", "footer"]):
        tag.decompose()

    sections = extract_sections(content, url)

    # Empty guard: sections
    if len(sections) < MIN_SECTIONS_NEEDED:
        log.debug(f"Too few sections ({len(sections)}) at {url}")
        return None

    article = Article(
        uid=uid_from_url(url, "mpl"),
        source="medlineplus",
        url=url,
        title=title,
        sections=sections,
        modality="ct",
    )

    valid, reason = is_valid_article(article, "medlineplus")
    if not valid:
        log.debug(f"Article failed validation ({reason}): {url}")
        return None

    return article


def parse_topic_page(html: str, url: str) -> Article | None:
    """Parse /medlineplus/*.html topic overview pages."""
    soup = BeautifulSoup(html, "html.parser")

    title_tag = soup.find("h1")
    title = title_tag.get_text(strip=True) if title_tag else ""

    if not title or not is_english(title, url):
        return None

    # Topic pages have a summary section
    summary = (
        soup.find("div", class_="topic-summary") or
        soup.find("div", id="topic-summary") or
        soup.find("section", class_="topic-body")
    )

    paragraphs = []
    if summary:
        for p in summary.find_all("p"):
            t = p.get_text(separator=" ", strip=True)
            if len(t.split()) >= 4:
                paragraphs.append(t)

    if not paragraphs:
        return None

    text = clean_text(" ".join(paragraphs))
    if len(text.split()) < 30:
        return None

    article = Article(
        uid=uid_from_url(url, "mpl_topic"),
        source="medlineplus",
        url=url,
        title=title,
        sections=[{"heading": "Overview", "text": text}],
        modality="ct",
    )

    valid, reason = is_valid_article(article, "medlineplus")
    if not valid:
        return None

    return article


# ── Link discovery ────────────────────────────────────────────────────

def extract_ency_links(html: str) -> list[str]:
    """Find all /ency/article/ links on a page for BFS expansion."""
    soup = BeautifulSoup(html, "html.parser")
    links = set()
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if "/ency/article/" not in href and "/ency/patientinstructions/" not in href:
            continue
        full = urljoin(MEDLINEPLUS_BASE, href)
        full, _ = urldefrag(full)         # strip #anchor
        if "medlineplus.gov" in urlparse(full).netloc:
            links.add(full.rstrip("/"))
    return list(links)


# ── Main collector ────────────────────────────────────────────────────

def collect_medlineplus(max_articles: int = MAX_ARTICLES_MEDLINEPLUS) -> list[Article]:
    """
    BFS crawler starting from CT seed URLs.
    Skips Spanish pages, empty articles, and already-saved UIDs.
    """
    session = make_session()
    existing_uids = load_existing_uids(MERGED_FILE)

    visited: set[str] = set()
    queue: list[str] = [u.rstrip("/") for u in MEDLINEPLUS_CT_SEEDS]
    articles: list[Article] = []

    skipped_language = 0
    skipped_empty    = 0
    skipped_dup      = 0

    log.info(f"=== MedlinePlus collector — target: {max_articles} articles ===")
    log.info(f"Seeds: {len(queue)} URLs")

    while queue and len(articles) < max_articles:
        url = queue.pop(0)
        url, _ = urldefrag(url)
        url = url.rstrip("/")

        if url in visited:
            continue
        visited.add(url)

        response = safe_get(session, url)
        if response is None:
            continue

        html = response.text

        # Parse according to page type
        if "/ency/article/" in url or "/ency/patientinstructions/" in url:
            article = parse_encyclopedia_article(html, url)
        elif url.endswith(".html") or "/medlineplus/" in url:
            article = parse_topic_page(html, url)
        else:
            article = None

        # Save if valid and not duplicate
        if article is not None:
            if article.uid in existing_uids:
                skipped_dup += 1
                log.debug(f"Duplicate skipped: {article.uid}")
            else:
                save_article(article, MERGED_FILE)
                existing_uids.add(article.uid)
                articles.append(article)
                log.info(
                    f"[{len(articles):>3}/{max_articles}] MedlinePlus "
                    f"({article.word_count():>5} words) "
                    f"{article.title[:60]}"
                )
        else:
            skipped_empty += 1

        # BFS: discover new links
        for link in extract_ency_links(html):
            if link not in visited:
                queue.append(link)

    log.info(
        f"MedlinePlus done: {len(articles)} saved | "
        f"skipped: {skipped_empty} empty, {skipped_dup} duplicates, "
        f"{skipped_language} non-English | "
        f"visited: {len(visited)} URLs"
    )
    return articles
