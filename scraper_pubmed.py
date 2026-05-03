"""
scraper_pubmed.py — PubMed + optional PMC full text collector.
"""

import re
import xml.etree.ElementTree as ET
from typing import Optional

from config import (
    MAX_ARTICLES_PUBMED,
    MAX_ARTICLES_PUBMED_BY_MODALITY,
    MERGED_FILE,
    MIN_ABSTRACT_WORDS,
    PMC_BATCH,
    PUBMED_BATCH,
    PUBMED_EMAIL,
    PUBMED_FETCH,
    PUBMED_LINK,
    PUBMED_QUERIES_BY_MODALITY,
    PUBMED_SEARCH,
    PUBMED_TOOL,
    PUBMED_YEAR_FILTER,
)
from utils import (
    Article,
    clean_text,
    is_valid_article,
    load_existing_uids,
    log,
    make_session,
    normalize_heading,
    safe_get,
    save_article,
)


PMC_SKIP_SECTIONS = {
    "references",
    "bibliography",
    "acknowledgements",
    "acknowledgments",
    "competing interests",
    "author contributions",
    "funding",
    "abbreviations",
    "supplementary material",
    "conflict of interest",
    "financial disclosure",
    "disclosures",
    "author information",
    "ethics",
    "data availability",
    "supporting information",
}

MIN_PUBMED_ABSTRACT_WORDS_HARD = 50

def is_bad_pubmed_title(title: str) -> bool:
    """
    Reject clearly unusable PubMed titles.
    Many bracketed titles are translated/non-English or '[Not Available]'.
    """
    if not title:
        return True

    t = title.strip()
    t_lower = t.lower().strip(" .")

    bad_exact = {
        "[not available]",
        "not available",
        "[not available].",
    }

    if t_lower in bad_exact:
        return True

    # Usually translated/non-English title format in PubMed
    if t.startswith("[") and t.endswith("]."):
        return True

    if t.startswith("[") and t.endswith("]"):
        return True

    return False


def is_too_short_pubmed_abstract(article: Article) -> bool:
    """
    Soft length filter.
    We only reject extremely short PubMed records if they do not have PMC full text.
    This avoids losing useful abstracts while removing very weak evidence.
    """
    if article.section_type == "pmc_fulltext":
        return False

    text = article.abstract or " ".join(
        section.get("text", "")
        for section in article.sections
    )

    return len(text.split()) < MIN_PUBMED_ABSTRACT_WORDS_HARD

PUBMED_MODALITY_TERMS = {
    "ct": [
        "ct",
        "computed tomography",
        "tomography, x-ray computed",
        "cat scan",
        "cone-beam computed tomography",
        "cbct",
        "pet/ct",
        "pet-ct",
    ],
    "mri": [
        "mri",
        "magnetic resonance imaging",
        "magnetic resonance",
        "magnetic resonance angiography",
        "gadolinium",
        "pet/mr",
        "pet-mri",
    ],
    "ultrasound": [
        "ultrasound",
        "ultrasonography",
        "sonography",
        "sonographic",
        "echocardiography",
        "echocardiographic",
        "doppler",
        "pocus",
    ],
    "xray": [
        "x-ray",
        "x ray",
        "xray",
        "radiography",
        "radiographic",
        "radiograph",
        "mammography",
        "mammographic",
        "fluoroscopy",
        "fluoroscopic",
        "angiography",
        "angiographic",
    ],
    "nuclear": [
        "nuclear medicine",
        "pet",
        "positron emission tomography",
        "spect",
        "single-photon emission",
        "radionuclide",
        "radiotracer",
        "radioactive tracer",
        "scintigraphy",
        "bone scan",
        "theranostic",
        "theranostics",
    ],
}


def term_in_text(term: str, text: str) -> bool:
    term = term.lower().strip()
    text = text.lower()

    return re.search(rf"\b{re.escape(term)}\b", text) is not None


def pubmed_article_mentions_modality(article: Article, modality: str) -> bool:
    """
    Keep PubMed articles only if the target modality is explicitly mentioned
    in title, abstract/sections, or MeSH terms.

    Uses regex word boundaries to avoid false positives such as:
    - 'spect' matching 'spectrum'
    - 'pet' matching unrelated substrings
    """
    terms = PUBMED_MODALITY_TERMS.get(modality, [])

    if not terms:
        return True

    title = article.title.lower()
    abstract = article.abstract.lower()

    sections_text = " ".join(
        section.get("heading", "") + " " + section.get("text", "")
        for section in article.sections
    ).lower()

    mesh_text = " ".join(article.mesh_terms).lower()

    searchable_text = f"{title} {abstract} {sections_text} {mesh_text}"

    return any(term_in_text(term, searchable_text) for term in terms)


def parse_structured_abstract(abstract: str) -> list[dict]:
    if not abstract:
        return []

    headings = [
        "BACKGROUND AND OBJECTIVES",
        "BACKGROUND",
        "OBJECTIVE",
        "OBJECTIVES",
        "AIM",
        "AIMS",
        "INTRODUCTION",
        "PURPOSE",
        "METHODS",
        "METHOD",
        "MATERIALS AND METHODS",
        "MATERIALS",
        "DESIGN",
        "SETTING",
        "PARTICIPANTS",
        "INTERVENTIONS",
        "INTERVENTION",
        "MAIN OUTCOME MEASURES",
        "MAIN OUTCOME MEASURE",
        "RESULTS",
        "RESULT",
        "FINDINGS",
        "FINDING",
        "CONCLUSION",
        "CONCLUSIONS",
        "DISCUSSION",
        "INTERPRETATION",
        "SIGNIFICANCE",
        "SUMMARY",
        "IMPORTANCE",
        "UNLABELLED",
    ]

    headings = sorted(headings, key=len, reverse=True)
    pattern = r"\b(" + "|".join(re.escape(h) for h in headings) + r")\s*:"

    matches = list(re.finditer(pattern, abstract, flags=re.IGNORECASE))

    if not matches:
        return [{
            "heading": "ABSTRACT",
            "text": clean_text(abstract),
        }]

    sections = []

    if matches[0].start() > 0:
        intro_text = clean_text(abstract[:matches[0].start()])
        if len(intro_text.split()) >= 8:
            sections.append({
                "heading": "ABSTRACT",
                "text": intro_text,
            })

    for i, match in enumerate(matches):
        heading = normalize_heading(match.group(1))
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(abstract)

        text = clean_text(abstract[start:end])

        if len(text.split()) < 8:
            continue

        if sections and sections[-1]["heading"] == heading:
            sections[-1]["text"] = clean_text(sections[-1]["text"] + " " + text)
        else:
            sections.append({
                "heading": heading,
                "text": text,
            })

    if not sections:
        return [{
            "heading": "ABSTRACT",
            "text": clean_text(abstract),
        }]

    return sections


def extract_abstract_and_sections(article_el: ET.Element) -> tuple[str, list[dict]]:
    abstract_el = article_el.find("Abstract")

    if abstract_el is None:
        return "", []

    abstract_parts = []
    labelled_sections = []

    for ab_text in abstract_el.findall("AbstractText"):
        label = ab_text.get("Label", "")
        heading = normalize_heading(label or "ABSTRACT")

        text = clean_text("".join(ab_text.itertext()).strip())

        if not text:
            continue

        if label:
            abstract_parts.append(f"{heading}: {text}")
        else:
            abstract_parts.append(text)

        if len(text.split()) >= 8:
            labelled_sections.append({
                "heading": heading,
                "text": text,
            })

    abstract = clean_text(" ".join(abstract_parts))

    if labelled_sections:
        return abstract, labelled_sections

    return abstract, parse_structured_abstract(abstract)


def esearch(session, query: str, retmax: int = 10_000) -> tuple[list[str], int]:
    query_with_year = f"({query}){PUBMED_YEAR_FILTER}"

    params = {
        "db": "pubmed",
        "term": query_with_year,
        "retmax": retmax,
        "retmode": "json",
        "sort": "relevance",
        "tool": PUBMED_TOOL,
        "email": PUBMED_EMAIL,
    }

    response = safe_get(session, PUBMED_SEARCH, params=params)

    if response is None:
        return [], 0

    try:
        data = response.json()
        result = data.get("esearchresult", {})

        pmids = result.get("idlist", [])
        total = int(result.get("count", 0))

        return pmids, total

    except Exception as exc:
        log.error(f"ESearch parse error for query {query[:60]} — {exc}")
        return [], 0


def efetch_pubmed_batch(session, pmids: list[str]) -> Optional[str]:
    if not pmids:
        return None

    params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "xml",
        "rettype": "abstract",
        "tool": PUBMED_TOOL,
        "email": PUBMED_EMAIL,
    }

    response = safe_get(session, PUBMED_FETCH, params=params, timeout=30)

    return response.text if response else None


def elink_pmc(session, pmids: list[str]) -> dict[str, str]:
    if not pmids:
        return {}

    params = {
        "dbfrom": "pubmed",
        "db": "pmc",
        "id": ",".join(pmids),
        "tool": PUBMED_TOOL,
        "email": PUBMED_EMAIL,
        "retmode": "xml",
    }

    response = safe_get(session, PUBMED_LINK, params=params, timeout=30)

    if response is None:
        return {}

    mapping = {}

    try:
        root = ET.fromstring(response.text)

        for linkset in root.findall(".//LinkSet"):
            id_el = linkset.find("IdList/Id")

            if id_el is None or not id_el.text:
                continue

            pmid = id_el.text.strip()

            for linkset_db in linkset.findall("LinkSetDb"):
                if linkset_db.findtext("DbTo", "") != "pmc":
                    continue

                link_id = linkset_db.find("Link/Id")

                if link_id is not None and link_id.text:
                    mapping[pmid] = link_id.text.strip()
                    break

    except ET.ParseError as exc:
        log.error(f"ELink XML parse error — {exc}")

    return mapping


def efetch_pmc_batch(session, pmcids: list[str]) -> Optional[str]:
    if not pmcids:
        return None

    params = {
        "db": "pmc",
        "id": ",".join(pmcids),
        "retmode": "xml",
        "tool": PUBMED_TOOL,
        "email": PUBMED_EMAIL,
    }

    response = safe_get(session, PUBMED_FETCH, params=params, timeout=60)

    return response.text if response else None


def parse_pubmed_xml(xml_text: str, query_used: str, modality: str) -> list[Article]:
    articles = []

    try:
        root = ET.fromstring(xml_text)

    except ET.ParseError as exc:
        log.error(f"PubMed XML parse error — {exc}")
        return []

    for pub_article in root.findall(".//PubmedArticle"):
        citation = pub_article.find("MedlineCitation")

        if citation is None:
            continue

        pmid = citation.findtext("PMID", "").strip()

        if not pmid:
            continue

        article_el = citation.find("Article")

        if article_el is None:
            continue

        title_el = article_el.find("ArticleTitle")

        if title_el is None:
            continue

        title = clean_text("".join(title_el.itertext()).strip())

        if not title or len(title) < 5:
            continue

        if is_bad_pubmed_title(title):
            log.debug(f"PMID {pmid}: bad title skipped — {title}")
            continue

        abstract, sections = extract_abstract_and_sections(article_el)

        if abstract and len(abstract.split()) < MIN_ABSTRACT_WORDS:
            log.debug(f"PMID {pmid}: short abstract, may still use PMC full text")

        authors = []

        author_list = article_el.find("AuthorList")

        if author_list is not None:
            for author in author_list.findall("Author"):
                last = author.findtext("LastName", "").strip()
                first = author.findtext("ForeName", "").strip()

                if last:
                    authors.append(f"{last} {first}".strip())

        journal = ""

        journal_el = article_el.find("Journal")

        if journal_el is not None:
            journal = journal_el.findtext("Title", "").strip()

        pub_year = ""

        pub_date = citation.find(".//PubDate")

        if pub_date is not None:
            pub_year = pub_date.findtext("Year", "").strip()

            if not pub_year:
                medline_date = pub_date.findtext("MedlineDate", "").strip()
                match = re.search(r"\b(19|20)\d{2}\b", medline_date)

                if match:
                    pub_year = match.group(0)

        mesh_terms = []

        mesh_list = citation.find("MeshHeadingList")

        if mesh_list is not None:
            for heading in mesh_list.findall("MeshHeading"):
                descriptor = heading.find("DescriptorName")

                if descriptor is not None and descriptor.text:
                    mesh_terms.append(descriptor.text.strip())

        article = Article(
            uid=f"pmid_{pmid}",
            source="pubmed",
            url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
            title=title,
            abstract=abstract,
            sections=sections,
            modality=modality,
            pmid=pmid,
            mesh_terms=mesh_terms,
            authors=authors,
            journal=journal,
            pub_year=pub_year,
            query_used=query_used,
        )

        article.ensure_sections()
        articles.append(article)

    return articles


def extract_pmc_sections_from_sec(sec: ET.Element, output: list[dict]) -> None:
    title_el = sec.find("title")

    if title_el is not None:
        heading = normalize_heading("".join(title_el.itertext()).strip())
    else:
        heading = "CONTENT"

    heading_lower = heading.lower()

    if heading_lower in PMC_SKIP_SECTIONS:
        return

    if any(skip in heading_lower for skip in PMC_SKIP_SECTIONS):
        return

    paragraphs = []

    for p in sec.findall("p"):
        text = clean_text("".join(p.itertext()).strip())

        if text and len(text.split()) >= 8:
            paragraphs.append(text)

    if paragraphs:
        output.append({
            "heading": heading,
            "text": clean_text(" ".join(paragraphs)),
        })

    for child_sec in sec.findall("sec"):
        extract_pmc_sections_from_sec(child_sec, output)


def parse_pmc_xml(xml_text: str) -> dict[str, list[dict]]:
    pmid_to_sections = {}

    try:
        root = ET.fromstring(xml_text)

    except ET.ParseError as exc:
        log.error(f"PMC XML parse error — {exc}")
        return {}

    for article in root.findall(".//article"):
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

        sections = []

        for sec in body.findall("sec"):
            extract_pmc_sections_from_sec(sec, sections)

        if sections:
            pmid_to_sections[pmid] = sections

    return pmid_to_sections


def collect_pubmed(max_articles: int = MAX_ARTICLES_PUBMED) -> list[Article]:
    session = make_session()
    existing_uids = load_existing_uids(MERGED_FILE)

    collected = []
    seen_this_run = set()
    skipped_duplicates = 0

    total_queries = sum(len(qs) for qs in PUBMED_QUERIES_BY_MODALITY.values())

    log.info(f"=== PubMed collector — target: {max_articles} articles ===")
    log.info(f"Modalities: {list(PUBMED_QUERIES_BY_MODALITY.keys())}")
    log.info(f"Queries: {total_queries}")

    query_counter = 0

    for modality, queries in PUBMED_QUERIES_BY_MODALITY.items():
        per_modality_limit = MAX_ARTICLES_PUBMED_BY_MODALITY.get(modality, 0)
        saved_for_modality = 0

        if per_modality_limit <= 0:
            continue

        log.info(f"\n── PUBMED MODALITY: {modality.upper()} target={per_modality_limit} ──")

        for query in queries:
            if saved_for_modality >= per_modality_limit:
                break

            if len(collected) >= max_articles:
                break

            query_counter += 1
            log.info(f"[{query_counter}/{total_queries}] {query[:80]}")

            pmids, total = esearch(
                session,
                query,
                retmax=min(500, per_modality_limit * 4),
            )

            if not pmids:
                log.info("  No PMIDs found.")
                continue

            log.info(f"  Found {total} total, processing {len(pmids)} PMIDs")

            batch_articles = []

            for start in range(0, len(pmids), PUBMED_BATCH):
                batch = pmids[start:start + PUBMED_BATCH]
                xml_text = efetch_pubmed_batch(session, batch)

                if xml_text:
                    batch_articles.extend(
                        parse_pubmed_xml(xml_text, query, modality)
                    )

            pmid_to_pmcid = elink_pmc(
                session,
                [a.pmid for a in batch_articles],
            )

            pmc_sections = {}
            pmcids = list(pmid_to_pmcid.values())

            for start in range(0, len(pmcids), PMC_BATCH):
                sub_batch = pmcids[start:start + PMC_BATCH]
                pmc_xml = efetch_pmc_batch(session, sub_batch)

                if pmc_xml:
                    pmc_sections.update(parse_pmc_xml(pmc_xml))

            saved_this_query = 0

            for article in batch_articles:
                if saved_for_modality >= per_modality_limit:
                    break

                if len(collected) >= max_articles:
                    break

                if article.uid in existing_uids or article.uid in seen_this_run:
                    skipped_duplicates += 1
                    continue

                section_type = "structured_abstract"
                if article.pmid in pmc_sections:
                    article.sections = pmc_sections[article.pmid]
                    article.pmc_id = pmid_to_pmcid.get(article.pmid, "")
                    section_type = "pmc_fulltext"

                elif (
                    article.sections
                    and len(article.sections) == 1
                    and article.sections[0]["heading"] == "ABSTRACT"
                ):
                    section_type = "abstract_fallback"

                article.section_type = section_type
                article.ensure_sections()

                if is_too_short_pubmed_abstract(article):
                    log.debug(
                        f"PMID {article.pmid} skipped: very short abstract "
                        f"({len(article.abstract.split())} words)"
                    )
                    continue

                if not pubmed_article_mentions_modality(article, modality):
                    log.debug(
                        f"PMID {article.pmid} skipped: modality '{modality}' not explicitly "
                        f"mentioned in title/abstract/sections/MeSH"
                    )
                    continue

                valid, reason = is_valid_article(article, "pubmed")

                if not valid:
                    log.debug(f"PMID {article.pmid} skipped: {reason}")
                    continue

                save_article(article, MERGED_FILE)

                existing_uids.add(article.uid)
                seen_this_run.add(article.uid)
                collected.append(article)

                saved_for_modality += 1
                saved_this_query += 1

                log.info(
                    f"  [{saved_for_modality:>3}/{per_modality_limit}] "
                    f"{modality} | PMID:{article.pmid} | "
                    f"{article.word_count():>4}w | {section_type} | "
                    f"{article.title[:65]}"
                )

            log.info(f"  Query saved {saved_this_query} new articles")

    log.info(
        f"\nPubMed done: {len(collected)} saved | "
        f"{skipped_duplicates} duplicates skipped"
    )

    return collected


if __name__ == "__main__":
    collect_pubmed()