"""
collector.py — Main orchestrator, statistics, and validation.

Usage:
    python collector.py                     # collect everything
    python collector.py --source medline    # MedlinePlus only
    python collector.py --source pubmed     # PubMed only
    python collector.py --stats             # show corpus statistics
    python collector.py --validate          # check JSONL integrity
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from config import (
    MAX_ARTICLES_MEDLINEPLUS, MAX_ARTICLES_PUBMED,
    MERGED_FILE, OUTPUT_DIR,
)
from utils import log, count_articles
from scraper_medlineplus import collect_medlineplus
from scraper_pubmed import collect_pubmed


# ── Statistics ────────────────────────────────────────────────────────

def compute_stats(filepath: Path) -> dict:
    if not filepath.exists():
        return {"error": "Corpus file not found. Run collection first."}

    docs = []
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    docs.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    if not docs:
        return {"total_articles": 0}

    sources      = Counter()
    modalities   = Counter()
    word_counts  = []
    has_abstract = 0
    has_sections = 0
    has_mesh     = 0
    has_year     = 0
    section_counts = []
    years        = Counter()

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

        year = doc.get("pub_year", "")
        if year:
            has_year += 1
            years[year] += 1

        # Word count
        if sections:
            full = "\n".join(
                f"{s.get('heading','')} {s.get('text','')}" for s in sections
            )
        else:
            full = f"{doc.get('title','')} {abstract}"
        word_counts.append(len(full.split()))

    total = len(docs)
    wc_sorted = sorted(word_counts)

    return {
        "total_articles":   total,
        "by_source":        dict(sources),
        "by_modality":      dict(modalities),
        "word_counts": {
            "min":    wc_sorted[0],
            "max":    wc_sorted[-1],
            "median": wc_sorted[total // 2],
            "mean":   round(sum(word_counts) / total),
            "total":  sum(word_counts),
        },
        "coverage": {
            "has_abstract":   f"{has_abstract}/{total}",
            "has_sections":   f"{has_sections}/{total}",
            "has_mesh_terms": f"{has_mesh}/{total}",
            "has_pub_year":   f"{has_year}/{total}",
        },
        "avg_sections_medlineplus": (
            round(sum(section_counts) / len(section_counts), 1)
            if section_counts else 0
        ),
        "top_publication_years": dict(years.most_common(5)),
        "estimated_chunks_350tok": round(sum(word_counts) / 250),
    }


def print_stats(stats: dict) -> None:
    if "error" in stats:
        log.warning(stats["error"])
        return
    print("\n" + "="*62)
    print("  IMAGING CORPUS — STATISTICS")
    print("="*62)
    print(f"  Total articles:          {stats['total_articles']}")
    print()
    print("  By source:")
    for src, n in stats["by_source"].items():
        print(f"    {src:<28} {n:>5} articles")
    print()
    print("  By modality:")
    for mod, n in stats.get("by_modality", {}).items():
        print(f"    {mod:<28} {n:>5} articles")
    print()
    print("  Word counts:")
    wc = stats["word_counts"]
    for label, val in [("Min", wc["min"]), ("Median", wc["median"]),
                       ("Mean", wc["mean"]), ("Max", wc["max"]),
                       ("Total", wc["total"])]:
        print(f"    {label:<10} {val:>8}")
    print()
    print("  Metadata coverage:")
    for k, v in stats["coverage"].items():
        print(f"    {k:<28} {v}")
    print()
    if stats.get("top_publication_years"):
        print("  Top publication years:")
        for yr, n in stats["top_publication_years"].items():
            print(f"    {yr}: {n}")
        print()
    print(f"  Avg sections (MedlinePlus): {stats['avg_sections_medlineplus']}")
    print(f"  Estimated chunks (~350 tok): {stats['estimated_chunks_350tok']}")
    print("="*62 + "\n")


# ── Validation ────────────────────────────────────────────────────────

def validate_corpus(filepath: Path) -> bool:
    log.info("Validating corpus integrity...")
    errors = 0
    uids   = set()
    dups   = 0
    empty  = 0
    total  = 0

    with open(filepath, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            total += 1
            try:
                doc = json.loads(line)
            except json.JSONDecodeError as e:
                log.error(f"  Line {i}: invalid JSON — {e}")
                errors += 1
                continue

            uid = doc.get("uid", "")
            if not uid:
                log.warning(f"  Line {i}: missing UID")
                errors += 1
            if uid in uids:
                dups += 1
            uids.add(uid)

            has_text = bool(doc.get("abstract")) or bool(doc.get("sections"))
            if not has_text:
                log.warning(f"  Line {i}: no text content (uid={uid})")
                empty += 1

    log.info(f"  Articles read:      {total}")
    log.info(f"  Unique UIDs:        {len(uids)}")
    log.info(f"  Duplicate UIDs:     {dups}")
    log.info(f"  Empty content:      {empty}")
    log.info(f"  JSON errors:        {errors}")

    ok = errors == 0 and dups == 0 and empty == 0
    if ok:
        log.info("  ✓ Corpus is valid")
    else:
        log.warning("  ⚠ Issues found — check the log")
    return ok


# ── Entry point ───────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Medical Imaging Corpus Collector (MedlinePlus + PubMed)"
    )
    parser.add_argument(
        "--source", choices=["medline", "pubmed", "both"], default="both",
    )
    parser.add_argument("--stats",    action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--max-medline", type=int, default=MAX_ARTICLES_MEDLINEPLUS)
    parser.add_argument("--max-pubmed",  type=int, default=MAX_ARTICLES_PUBMED)
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.stats:
        print_stats(compute_stats(MERGED_FILE))
        return
    if args.validate:
        if MERGED_FILE.exists():
            validate_corpus(MERGED_FILE)
        else:
            log.error(f"No corpus file at {MERGED_FILE}")
        return

    log.info("╔══════════════════════════════════════════════╗")
    log.info("║   Medical Imaging Corpus Collector           ║")
    log.info(f"║   Output: {MERGED_FILE.name:<35}║")
    log.info("╚══════════════════════════════════════════════╝")

    total_new = 0

    if args.source in ("medline", "both"):
        arts = collect_medlineplus(max_articles=args.max_medline)
        total_new += len(arts)
        log.info(f"MedlinePlus: {len(arts)} new articles saved")

    if args.source in ("pubmed", "both"):
        arts = collect_pubmed(max_articles=args.max_pubmed)
        total_new += len(arts)
        log.info(f"PubMed: {len(arts)} new articles saved")

    log.info(f"\nNew articles this run: {total_new}")
    log.info(f"Total in corpus:       {count_articles(MERGED_FILE)}")

    print_stats(compute_stats(MERGED_FILE))
    if MERGED_FILE.exists():
        validate_corpus(MERGED_FILE)


if __name__ == "__main__":
    main()
