"""
collector.py — Corpus collection orchestrator.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from config import (
    MAX_ARTICLES_MEDLINEPLUS,
    MAX_ARTICLES_PUBMED,
    MERGED_FILE,
    OUTPUT_DIR,
)
from utils import count_articles, log


def collect_medlineplus_scrapy() -> int:
    try:
        from scrapy.crawler import CrawlerProcess
        from scrapy_medline import MedlinePlusSpider
    except ImportError as exc:
        log.error(
            f"Scrapy/bs4 missing: {exc}\n"
            "Install with: pip install scrapy beautifulsoup4"
        )
        return 0

    before = count_articles(MERGED_FILE)

    log.info("=== MedlinePlus Scrapy spider — starting ===")

    process = CrawlerProcess(settings={"LOG_LEVEL": "WARNING"})
    process.crawl(MedlinePlusSpider)
    process.start()

    after = count_articles(MERGED_FILE)
    added = after - before

    log.info(f"MedlinePlus done: {added} new articles saved")

    return added


def compute_stats(filepath: Path) -> dict:
    if not filepath.exists():
        return {"error": f"Corpus file not found: {filepath}"}

    docs = []
    json_errors = 0

    with open(filepath, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            try:
                docs.append(json.loads(line))
            except json.JSONDecodeError:
                json_errors += 1

    if not docs:
        return {
            "total_articles": 0,
            "json_errors": json_errors,
        }

    sources = Counter()
    modalities = Counter()
    years = Counter()
    word_counts = []
    section_counts = []

    has_abstract = 0
    has_sections = 0
    has_mesh = 0
    has_year = 0
    has_pmid = 0

    for doc in docs:
        sources[doc.get("source", "unknown")] += 1
        modalities[doc.get("modality", "unknown")] += 1

        abstract = doc.get("abstract", "")
        sections = doc.get("sections", [])

        if abstract:
            has_abstract += 1

        if sections:
            has_sections += 1
            section_counts.append(len(sections))

        if doc.get("mesh_terms"):
            has_mesh += 1

        if doc.get("pmid"):
            has_pmid += 1

        year = doc.get("pub_year", "")

        if year:
            has_year += 1
            years[year] += 1

        if sections:
            text = " ".join(
                f"{s.get('heading', '')} {s.get('text', '')}"
                for s in sections
            )
        else:
            text = f"{doc.get('title', '')} {abstract}"

        word_counts.append(len(text.split()))

    total = len(docs)
    wc_sorted = sorted(word_counts)

    return {
        "total_articles": total,
        "json_errors": json_errors,
        "by_source": dict(sources),
        "by_modality": dict(modalities),
        "word_counts": {
            "min": wc_sorted[0],
            "median": wc_sorted[total // 2],
            "mean": round(sum(word_counts) / total),
            "max": wc_sorted[-1],
            "total": sum(word_counts),
        },
        "coverage": {
            "has_abstract": f"{has_abstract}/{total}",
            "has_sections": f"{has_sections}/{total}",
            "has_mesh_terms": f"{has_mesh}/{total}",
            "has_pmid": f"{has_pmid}/{total}",
            "has_pub_year": f"{has_year}/{total}",
        },
        "avg_sections": (
            round(sum(section_counts) / len(section_counts), 1)
            if section_counts else 0
        ),
        "top_publication_years": dict(years.most_common(8)),
        "estimated_chunks_280_words": round(sum(word_counts) / 220),
    }


def print_stats(stats: dict) -> None:
    if "error" in stats:
        log.warning(stats["error"])
        return

    print("\n" + "=" * 66)
    print("  MEDICAL IMAGING CORPUS — STATISTICS")
    print("=" * 66)

    print(f"  Total articles:          {stats.get('total_articles', 0)}")
    print(f"  JSON errors:             {stats.get('json_errors', 0)}")
    print()

    print("  By source:")
    for source, count in stats.get("by_source", {}).items():
        print(f"    {source:<28} {count:>5}")

    print()

    print("  By modality:")
    for modality, count in stats.get("by_modality", {}).items():
        print(f"    {modality:<28} {count:>5}")

    print()

    print("  Word counts:")
    wc = stats.get("word_counts", {})

    for label in ["min", "median", "mean", "max", "total"]:
        print(f"    {label:<10} {wc.get(label, 0):>8}")

    print()

    print("  Metadata coverage:")
    for key, value in stats.get("coverage", {}).items():
        print(f"    {key:<28} {value}")

    if stats.get("top_publication_years"):
        print()
        print("  Top publication years:")
        for year, count in stats["top_publication_years"].items():
            print(f"    {year}: {count}")

    print()
    print(f"  Avg sections/article:      {stats.get('avg_sections', 0)}")
    print(f"  Estimated chunks:          {stats.get('estimated_chunks_280_words', 0)}")
    print("=" * 66 + "\n")


def validate_corpus(filepath: Path) -> bool:
    if not filepath.exists():
        log.error(f"No corpus file found at {filepath}")
        return False

    log.info("Validating corpus integrity...")

    total = 0
    json_errors = 0
    duplicate_uids = 0
    empty_content = 0
    missing_sections = 0
    missing_modality = 0
    uids = set()

    required_fields = {
        "uid",
        "source",
        "url",
        "title",
        "abstract",
        "sections",
        "modality",
        "pmid",
        "mesh_terms",
        "authors",
        "journal",
        "pub_year",
        "query_used",
    }

    missing_fields_counter = Counter()

    with open(filepath, encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue

            total += 1

            try:
                doc = json.loads(line)
            except json.JSONDecodeError as exc:
                log.error(f"Line {line_number}: invalid JSON — {exc}")
                json_errors += 1
                continue

            missing = required_fields - set(doc)

            for field in missing:
                missing_fields_counter[field] += 1

            uid = doc.get("uid", "")

            if uid in uids:
                duplicate_uids += 1
            else:
                uids.add(uid)

            sections = doc.get("sections", [])
            abstract = doc.get("abstract", "")

            if not sections:
                missing_sections += 1

            has_section_text = any(
                isinstance(s, dict) and s.get("text", "").strip()
                for s in sections
            )

            if not has_section_text and not abstract.strip():
                empty_content += 1

            if not doc.get("modality"):
                missing_modality += 1

    log.info(f"  Articles read:          {total}")
    log.info(f"  Unique UIDs:            {len(uids)}")
    log.info(f"  Duplicate UIDs:         {duplicate_uids}")
    log.info(f"  Missing sections:       {missing_sections}")
    log.info(f"  Empty content:          {empty_content}")
    log.info(f"  Missing modality:       {missing_modality}")
    log.info(f"  JSON errors:            {json_errors}")

    if missing_fields_counter:
        log.warning("  Missing fields:")
        for field, count in missing_fields_counter.items():
            log.warning(f"    {field}: {count}")

    ok = (
        json_errors == 0
        and duplicate_uids == 0
        and empty_content == 0
        and missing_sections == 0
        and missing_modality == 0
        and not missing_fields_counter
    )

    if ok:
        log.info("  ✓ Corpus is valid")
    else:
        log.warning("  ⚠ Corpus has issues")

    return ok


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Medical Imaging Corpus Collector"
    )

    parser.add_argument(
        "--source",
        choices=["medline", "pubmed", "all"],
        default="all",
    )
    parser.add_argument("--stats", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--max-medline", type=int, default=MAX_ARTICLES_MEDLINEPLUS)
    parser.add_argument("--max-pubmed", type=int, default=MAX_ARTICLES_PUBMED)

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.stats:
        print_stats(compute_stats(MERGED_FILE))
        return

    if args.validate:
        validate_corpus(MERGED_FILE)
        return

    log.info("╔══════════════════════════════════════════════╗")
    log.info("║  Medical Imaging Corpus Collector            ║")
    log.info(f"║  Output: {MERGED_FILE.name:<35}║")
    log.info("╚══════════════════════════════════════════════╝")

    total_new = 0

    if args.source in ("medline", "all"):
        added = collect_medlineplus_scrapy()
        total_new += added
        log.info(f"MedlinePlus: {added} new articles saved")

    if args.source in ("pubmed", "all"):
        from scraper_pubmed import collect_pubmed

        articles = collect_pubmed(max_articles=args.max_pubmed)
        total_new += len(articles)
        log.info(f"PubMed: {len(articles)} new articles saved")

    log.info(f"\nNew articles this run: {total_new}")
    log.info(f"Total corpus size:     {count_articles(MERGED_FILE)}")

    print_stats(compute_stats(MERGED_FILE))
    validate_corpus(MERGED_FILE)


if __name__ == "__main__":
    main()