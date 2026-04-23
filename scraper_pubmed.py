"""
scraper_pubmed.py — PubMed articles via NCBI E-utilities, with PMC full-text.

Workflow per query:
  1. ESearch  → get list of PMIDs matching the imaging query
  2. EFetch   → download abstracts + metadata in XML (pubmed db)
  3. ELink    → map PMIDs → PMCIDs for articles available in PubMed Central
  4. EFetch   → download full-text XML from PMC (pmc db) when available
  5. Enrich   → replace abstract-only articles with full body sections

Why prefer full text:
  - More concrete, detailed evidence for fact-checking
  - Section structure (Introduction / Methods / Results / Conclusions)
    mirrors the reasoning the LLM needs to apply
  - Falls back to abstract when PMC full text is unavailable
"""

import xml.etree.ElementTree as ET
from typing import Optional

from config import (
    PUBMED_SEARCH, PUBMED_FETCH, PUBMED_LINK,
    PUBMED_BATCH, PUBMED_EMAIL, PUBMED_TOOL,
    PUBMED_QUERIES_BY_MODALITY,
    MAX_ARTICLES_PUBMED,
    MIN_ABSTRACT_WORDS,
    MERGED_FILE,
)
from utils import (
    Article, log, make_session, safe_get,
    clean_text, save_article, load_existing_uids, is_valid_article,
)

# PMC sections that add no factual content
_PMC_SKIP_SECTIONS = frozenset({
    "references", "bibliography", "acknowledgements", "acknowledgments",
    "competing interests", "author contributions", "funding",
    "abbreviations", "supplementary material", "conflict of interest",
    "financial disclosure", "disclosures", "author information",
    "ethics", "data availability", "supporting information",
})

# PMC batch size — smaller than PubMed because full-text responses are large
PMC_BATCH = 20


# ── ESearch: get PMIDs for a query ────────────────────────────────────

def esearch(session, query: str, retmax: int = 10_000) -> tuple[list[str], int]:
    """Search PubMed and return (list_of_pmids, total_count)."""
    params = {
        "db":      "pubmed",
        "term":    query,
        "retmax":  retmax,
        "retmode": "json",
        "tool":    PUBMED_TOOL,
        "email":   PUBMED_EMAIL,
    }
    response = safe_get(session, PUBMED_SEARCH, params=params)
    if response is None:
        return [], 0
    try:
        data   = response.json()
        result = data.get("esearchresult", {})
        pmids  = result.get("idlist", [])
        total  = int(result.get("count", 0))
        log.debug(f"  ESearch '{query[:50]}': {total} total, got {len(pmids)} PMIDs")
        return pmids, total
    except Exception as e:
        log.error(f"  ESearch parse error for '{query[:50]}': {e}")
        return [], 0


# ── EFetch (PubMed): abstract XML ────────────────────────────────────

def efetch_batch(session, pmids: list[str]) -> Optional[str]:
    """Fetch PubMed records (abstract + metadata) for a list of PMIDs."""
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
    return response.text if response else None


# ── ELink: PubMed → PMC ID mapping ───────────────────────────────────

def elink_pmc(session, pmids: list[str]) -> dict[str, str]:
    """
    Return a dict mapping pmid → pmcid for articles available in PMC.
    Articles not in PMC (closed-access) are absent from the result.
    """
    if not pmids:
        return {}
    params = {
        "dbfrom": "pubmed",
        "db":     "pmc",
        "id":     ",".join(pmids),
        "tool":   PUBMED_TOOL,
        "email":  PUBMED_EMAIL,
        "retmode": "xml",
    }
    response = safe_get(session, PUBMED_LINK, params=params, timeout=30)
    if response is None:
        return {}

    pmid_to_pmcid: dict[str, str] = {}
    try:
        root = ET.fromstring(response.text)
        for linkset in root.findall(".//LinkSet"):
            idlist = linkset.find("IdList")
            if idlist is None:
                continue
            id_el = idlist.find("Id")
            if id_el is None or not id_el.text:
                continue
            pmid = id_el.text.strip()
            for lsdb in linkset.findall("LinkSetDb"):
                if lsdb.findtext("DbTo", "") != "pmc":
                    continue
                link_id = lsdb.find("Link/Id")
                if link_id is not None and link_id.text:
                    pmid_to_pmcid[pmid] = link_id.text.strip()
                    break
    except ET.ParseError as e:
        log.error(f"ELink XML parse error: {e}")

    log.debug(f"  ELink: {len(pmid_to_pmcid)}/{len(pmids)} PMIDs have PMC full text")
    return pmid_to_pmcid


# ── EFetch (PMC): full-text XML ───────────────────────────────────────

def efetch_pmc_batch(session, pmcids: list[str]) -> Optional[str]:
    """Fetch full-text JATS XML from PMC for a list of PMCIDs."""
    if not pmcids:
        return None
    params = {
        "db":      "pmc",
        "id":      ",".join(pmcids),
        "retmode": "xml",
        "tool":    PUBMED_TOOL,
        "email":   PUBMED_EMAIL,
    }
    response = safe_get(session, PUBMED_FETCH, params=params, timeout=60)
    return response.text if response else None


# ── PMC XML parser ────────────────────────────────────────────────────

def _extract_pmc_sections(
    element: ET.Element,
    sections: list[dict],
    depth: int = 0,
) -> None:
    """
    Recursively extract text sections from a PMC JATS <body> element.
    Skips reference lists, acknowledgements, and other non-factual sections.
    Flattens nested <sec> trees into a flat list of {heading, text} dicts.
    """
    for sec in element.findall("sec"):
        title_el = sec.find("title")
        heading  = "".join(title_el.itertext()).strip() if title_el is not None else ""

        # Skip administrative / non-content sections
        if heading.lower() in _PMC_SKIP_SECTIONS:
            continue
        if any(skip in heading.lower() for skip in _PMC_SKIP_SECTIONS):
            continue

        # Collect paragraphs directly inside this <sec>
        paragraphs = []
        for p in sec.findall("p"):
            text = "".join(p.itertext()).strip()
            if text and len(text.split()) >= 4:
                paragraphs.append(text)

        if paragraphs:
            sections.append({
                "heading": heading or "Content",
                "text":    clean_text(" ".join(paragraphs)),
            })

        # Recurse into sub-sections
        _extract_pmc_sections(sec, sections, depth + 1)


def parse_pmc_xml(xml_text: str) -> dict[str, list[dict]]:
    """
    Parse PMC full-text JATS XML.
    Returns dict mapping pmid → list of {heading, text} section dicts.
    Articles whose body yields no usable sections are omitted.
    """
    pmid_to_sections: dict[str, list[dict]] = {}
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as e:
        log.error(f"PMC XML parse error: {e}")
        return {}

    for article in root.findall(".//article"):
        # Extract PMID from article metadata
        pmid = ""
        for art_id in article.findall(".//article-id"):
            if art_id.get("pub-id-type") == "pmid" and art_id.text:
                pmid = art_id.text.strip()
                break

        if not pmid:
            continue

        body = article.find(".//body")
        if body is None:
            continue

        sections: list[dict] = []
        _extract_pmc_sections(body, sections)

        if sections:
            pmid_to_sections[pmid] = sections

    return pmid_to_sections


# ── PubMed XML parser (abstract + metadata) ───────────────────────────

def parse_pubmed_xml(xml_text: str, query_used: str, modality: str) -> list[Article]:
    """
    Parse PubMed XML response into Article objects.
    Articles without abstracts (or with very short ones) are skipped here;
    they may still be enriched later with PMC full text.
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

        pmid_el = citation.find("PMID")
        pmid = pmid_el.text.strip() if pmid_el is not None else ""
        if not pmid:
            continue

        article_el = citation.find("Article")
        if article_el is None:
            continue

        # Title
        title_el = article_el.find("ArticleTitle")
        title = ""
        if title_el is not None:
            title = "".join(title_el.itertext()).strip()
        title = clean_text(title)
        if not title or len(title) < 5:
            continue

        # Abstract
        abstract_parts = []
        abstract_el = article_el.find("Abstract")
        if abstract_el is not None:
            ab_texts = abstract_el.findall("AbstractText")
            nonempty = [ab for ab in ab_texts if "".join(ab.itertext()).strip()]
            all_labeled = nonempty and all(ab.get("Label") for ab in nonempty)
            for ab_text in ab_texts:
                label = ab_text.get("Label", "")
                text  = "".join(ab_text.itertext()).strip()
                if text:
                    abstract_parts.append(f"{label}: {text}" if label else text)
        abstract = clean_text(" ".join(abstract_parts))

        # Accept the article even with a short abstract — PMC may provide
        # the full text and the abstract will be replaced with sections.
        if not abstract and len(abstract.split()) < MIN_ABSTRACT_WORDS:
            log.debug(f"  PMID {pmid}: no abstract — may rely on PMC full text")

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

        articles.append(Article(
            uid=f"pmid_{pmid}",
            source="pubmed",
            url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            title=title,
            abstract=abstract,
            modality=modality,
            pmid=pmid,
            mesh_terms=mesh_terms,
            authors=authors,
            journal=journal,
            pub_year=pub_year,
            query_used=query_used,
        )
        articles.append(article)

    return articles


# ── Main collector ────────────────────────────────────────────────────

def collect_pubmed(max_articles: int = MAX_ARTICLES_PUBMED) -> list[Article]:
    """
    Collect imaging articles from PubMed using NCBI E-utilities.

    For each modality + query:
      1. ESearch  → PMIDs
      2. EFetch   → parse abstracts + metadata
      3. ELink    → find which PMIDs have PMC full text
      4. EFetch   → download PMC full text in batches
      5. Enrich   → replace abstract with body sections where available
    """
    session       = make_session()
    existing_uids = load_existing_uids(MERGED_FILE)

    articles:      list[Article] = []
    seen_this_run: set[str]      = set()
    skipped_dup                  = 0

    total_queries = sum(len(qs) for qs in PUBMED_QUERIES_BY_MODALITY.values())
    log.info(f"=== PubMed collector — target: {max_articles} articles ===")
    log.info(f"Modalities: {list(PUBMED_QUERIES_BY_MODALITY.keys())} | "
             f"Queries: {total_queries}")

    q_global = 0
    for modality, queries in PUBMED_QUERIES_BY_MODALITY.items():
        if len(articles) >= max_articles:
            break

        log.info(f"\n── Modality: {modality.upper()} ({len(queries)} queries) ──")

        for query in queries:
            if len(articles) >= max_articles:
                break
            q_global += 1
            log.info(f"[{q_global:>2}/{total_queries}] {query[:70]}")

            # Step 1 — ESearch
            pmids, total = esearch(
                session, query,
                retmax=min(500, max_articles * 2),
            )
            if not pmids:
                log.info("  No results for this query.")
                continue
            log.info(f"  Found {total} total, processing {len(pmids)} PMIDs")

            # Step 2 — EFetch (abstract + metadata) in batches
            batch_articles: list[Article] = []
            for batch_start in range(0, len(pmids), PUBMED_BATCH):
                batch    = pmids[batch_start : batch_start + PUBMED_BATCH]
                xml_text = efetch_batch(session, batch)
                if xml_text:
                    batch_articles.extend(
                        parse_pubmed_xml(xml_text, query, modality)
                    )

            # Step 3 — ELink: find which articles have PMC full text
            batch_pmids   = [a.pmid for a in batch_articles]
            pmid_to_pmcid = elink_pmc(session, batch_pmids)

            # Step 4 — Fetch PMC full text in sub-batches
            pmc_sections: dict[str, list[dict]] = {}
            pmcids_list = list(pmid_to_pmcid.values())
            for sub_start in range(0, len(pmcids_list), PMC_BATCH):
                sub_batch = pmcids_list[sub_start : sub_start + PMC_BATCH]
                pmc_xml   = efetch_pmc_batch(session, sub_batch)
                if pmc_xml:
                    pmc_sections.update(parse_pmc_xml(pmc_xml))

            # Step 5 — Enrich articles and save
            query_saved = 0
            for art in batch_articles:
                if len(articles) >= max_articles:
                    break

                # Deduplication
                if art.uid in existing_uids or art.uid in seen_this_run:
                    skipped_dup += 1
                    continue

                # Prefer PMC full text over abstract
                if art.pmid in pmc_sections:
                    art.sections = pmc_sections[art.pmid]
                    log.debug(
                        f"  PMID {art.pmid}: enriched with "
                        f"{len(art.sections)} PMC sections"
                    )

                # Validate — must have abstract OR sections
                valid, reason = is_valid_article(art, "pubmed")
                if not valid:
                    log.debug(f"  PMID {art.pmid}: skipped — {reason}")
                    continue

                save_article(art, MERGED_FILE)
                existing_uids.add(art.uid)
                seen_this_run.add(art.uid)
                articles.append(art)
                query_saved += 1

                has_full = "full" if art.sections else "abstract"
                log.info(
                    f"  [{len(articles):>3}/{max_articles}] "
                    f"PMID:{art.pmid} | {art.word_count():>4}w | "
                    f"{has_full} | {art.title[:50]}"
                )

            log.info(f"  Query saved {query_saved} new articles")

    log.info(
        f"\nPubMed done: {len(articles)} saved | "
        f"{skipped_dup} duplicates skipped"
    )
    return articles
