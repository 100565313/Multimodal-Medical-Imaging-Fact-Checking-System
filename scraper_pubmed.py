"""
scraper_pubmed.py — PubMed abstracts via NCBI E-utilities API.

Replaces Open-i (which is down/unreachable) with the official NCBI API.

Workflow per query:
  1. ESearch  → get list of PMIDs matching the CT query
  2. EFetch   → download full records (title + abstract + metadata) in XML
  3. Parse XML → Article objects

Why E-utilities over Open-i:
  - Always available (official NCBI infrastructure)
  - Returns structured XML with clean title/abstract/MeSH separation
  - Supports MeSH-controlled vocabulary queries for precise CT retrieval
  - No authentication required
  - Rate limit: 3 req/s without API key, 10 req/s with one (we stay under 3)
"""

import time
import xml.etree.ElementTree as ET
from typing import Optional

from config import (
    PUBMED_SEARCH, PUBMED_FETCH,
    PUBMED_BATCH, PUBMED_EMAIL, PUBMED_TOOL,
    PUBMED_CT_QUERIES,
    MAX_ARTICLES_PUBMED,
    MIN_ABSTRACT_WORDS,
    MERGED_FILE,
)
from utils import (
    Article, log, make_session, safe_get,
    clean_text, save_article, load_existing_uids, is_valid_article,
    SLEEP_BETWEEN_REQUESTS,
)


# ── ESearch: get PMIDs for a query ────────────────────────────────────

def esearch(session, query: str, retmax: int = 10000) -> tuple[list[str], int]:
    """
    Search PubMed and return (list_of_pmids, total_count).
    Uses usehistory=n for simplicity (direct PMID list, no WebEnv needed).
    """
    params = {
        "db":       "pubmed",
        "term":     query,
        "retmax":   retmax,
        "retmode":  "json",
        "tool":     PUBMED_TOOL,
        "email":    PUBMED_EMAIL,
    }
    response = safe_get(session, PUBMED_SEARCH, params=params)
    if response is None:
        return [], 0

    try:
        data    = response.json()
        result  = data.get("esearchresult", {})
        pmids   = result.get("idlist", [])
        total   = int(result.get("count", 0))
        log.debug(f"  ESearch '{query[:50]}': {total} total, got {len(pmids)} PMIDs")
        return pmids, total
    except Exception as e:
        log.error(f"  ESearch parse error for '{query[:50]}': {e}")
        return [], 0


# ── EFetch: download records in XML ──────────────────────────────────

def efetch_batch(session, pmids: list[str]) -> Optional[str]:
    """
    Fetch full PubMed records for a list of PMIDs.
    Returns raw XML string or None on failure.
    """
    if not pmids:
        return None
    params = {
        "db":      "pubmed",
        "id":      ",".join(pmids),
        "retmode": "xml",
        "rettype": "abstract",
        "tool":    PUBMED_TOOL,
        "email":   PUBMED_EMAIL,
    }
    response = safe_get(session, PUBMED_FETCH, params=params, timeout=30)
    if response is None:
        return None
    return response.text


# ── XML parser ────────────────────────────────────────────────────────

def parse_pubmed_xml(xml_text: str, query_used: str) -> list[Article]:
    """
    Parse PubMed XML response into Article objects.

    XML structure:
      <PubmedArticleSet>
        <PubmedArticle>
          <MedlineCitation>
            <PMID>12345</PMID>
            <Article>
              <ArticleTitle>...</ArticleTitle>
              <Abstract><AbstractText>...</AbstractText></Abstract>
              <AuthorList>...</AuthorList>
              <Journal><Title>...</Title><JournalIssue>...</JournalIssue></Journal>
            </Article>
            <MeshHeadingList>...</MeshHeadingList>
          </MedlineCitation>
        </PubmedArticle>
      </PubmedArticleSet>

    Empty-content guards:
      - Skip if no AbstractText element
      - Skip if abstract has fewer than MIN_ABSTRACT_WORDS words
      - Skip if title is missing or too short
    """
    articles = []

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        log.error(f"XML parse error: {e}")
        return []

    for pub_article in root.findall(".//PubmedArticle"):
        citation = pub_article.find("MedlineCitation")
        if citation is None:
            continue

        # PMID
        pmid_el = citation.find("PMID")
        pmid = pmid_el.text.strip() if pmid_el is not None else ""
        if not pmid:
            continue

        article_el = citation.find("Article")
        if article_el is None:
            continue

        # Title — empty guard
        title_el = article_el.find("ArticleTitle")
        title = ""
        if title_el is not None:
            # ArticleTitle can contain sub-elements; get all text
            title = "".join(title_el.itertext()).strip()
        title = clean_text(title)
        if not title or len(title) < 5:
            log.debug(f"  PMID {pmid}: skipping — no title")
            continue

        # Abstract — empty guard
        abstract_parts = []
        abstract_el = article_el.find("Abstract")
        if abstract_el is not None:
            for ab_text in abstract_el.findall("AbstractText"):
                label = ab_text.get("Label", "")
                text  = "".join(ab_text.itertext()).strip()
                if text:
                    if label:
                        abstract_parts.append(f"{label}: {text}")
                    else:
                        abstract_parts.append(text)

        abstract = clean_text(" ".join(abstract_parts))
        word_count = len(abstract.split())

        if word_count < MIN_ABSTRACT_WORDS:
            log.debug(
                f"  PMID {pmid}: skipping — abstract too short "
                f"({word_count} words): '{title[:50]}'"
            )
            continue

        # Authors
        authors = []
        author_list = article_el.find("AuthorList")
        if author_list is not None:
            for author in author_list.findall("Author"):
                last  = author.findtext("LastName", "")
                first = author.findtext("ForeName", "")
                if last:
                    authors.append(f"{last} {first}".strip())

        # Journal
        journal = ""
        journal_el = article_el.find("Journal")
        if journal_el is not None:
            journal = journal_el.findtext("Title", "").strip()

        # Publication year
        pub_year = ""
        pub_date = citation.find(".//PubDate")
        if pub_date is not None:
            pub_year = pub_date.findtext("Year", "").strip()

        # MeSH terms
        mesh_terms = []
        mesh_list = citation.find("MeshHeadingList")
        if mesh_list is not None:
            for heading in mesh_list.findall("MeshHeading"):
                descriptor = heading.find("DescriptorName")
                if descriptor is not None:
                    mesh_terms.append(descriptor.text.strip())

        article = Article(
            uid=f"pmid_{pmid}",
            source="pubmed",
            url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            title=title,
            abstract=abstract,
            modality="ct",
            pmid=pmid,
            mesh_terms=mesh_terms,
            authors=authors,
            journal=journal,
            pub_year=pub_year,
            query_used=query_used,
        )

        valid, reason = is_valid_article(article, "pubmed")
        if not valid:
            log.debug(f"  PMID {pmid}: validation failed — {reason}")
            continue

        articles.append(article)

    return articles


# ── Main collector ────────────────────────────────────────────────────

def collect_pubmed(max_articles: int = MAX_ARTICLES_PUBMED) -> list[Article]:
    """
    Collect CT abstracts from PubMed using NCBI E-utilities.

    For each query:
      1. ESearch → get PMIDs
      2. EFetch in batches of PUBMED_BATCH → parse XML
      3. Deduplicate by PMID across queries
    """
    session = make_session()
    existing_uids = load_existing_uids(MERGED_FILE)

    articles: list[Article] = []
    seen_this_run: set[str] = set()

    skipped_empty = 0
    skipped_dup   = 0

    log.info(f"=== PubMed collector — target: {max_articles} articles ===")
    log.info(f"CT queries: {len(PUBMED_CT_QUERIES)}")

    for q_idx, query in enumerate(PUBMED_CT_QUERIES, 1):
        if len(articles) >= max_articles:
            log.info(f"Target reached ({max_articles}). Stopping.")
            break

        log.info(f"[Query {q_idx:>2}/{len(PUBMED_CT_QUERIES)}] {query[:70]}")

        # Step 1 — ESearch
        pmids, total = esearch(session, query, retmax=min(500, max_articles * 2))
        if not pmids:
            log.info(f"  No results for this query.")
            continue
        log.info(f"  Found {total} total, processing {len(pmids)} PMIDs")

        # Step 2 — EFetch in batches
        query_saved = 0
        for batch_start in range(0, len(pmids), PUBMED_BATCH):
            if len(articles) >= max_articles:
                break

            batch = pmids[batch_start : batch_start + PUBMED_BATCH]
            xml_text = efetch_batch(session, batch)

            if not xml_text:
                log.warning(f"  Empty EFetch response for batch starting {batch_start}")
                continue

            # Step 3 — Parse XML
            parsed = parse_pubmed_xml(xml_text, query)

            for art in parsed:
                if len(articles) >= max_articles:
                    break

                # Deduplication
                if art.uid in existing_uids or art.uid in seen_this_run:
                    skipped_dup += 1
                    continue

                save_article(art, MERGED_FILE)
                existing_uids.add(art.uid)
                seen_this_run.add(art.uid)
                articles.append(art)
                query_saved += 1

                log.info(
                    f"  [{len(articles):>3}/{max_articles}] "
                    f"PMID:{art.pmid} | {art.word_count():>4} words | "
                    f"{art.title[:55]}"
                )

        log.info(f"  Query saved {query_saved} new articles")

    log.info(
        f"PubMed done: {len(articles)} saved | "
        f"skipped: {skipped_empty} empty, {skipped_dup} duplicates"
    )
    return articles
