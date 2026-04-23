"""
chunker.py — Splits corpus articles into RAG-ready chunks.

Key design decisions:
  - MedlinePlus: one chunk per section (sections are already semantic units).
    If a section exceeds MAX_CHUNK_WORDS, split it respecting sentence boundaries.
  - PubMed: split abstract into overlapping sentence windows so context
    is not lost at chunk boundaries.
  - Every chunk carries full metadata so the RAG system can cite its source.
  - Chunks that are too short are dropped — they add noise without evidence.
"""

import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(iterable, **kwargs):
        return iterable

# ── Chunking parameters ───────────────────────────────────────────────
MAX_CHUNK_WORDS  = 280   # ~350 tokens (word ≈ 1.25 tokens on average)
MIN_CHUNK_WORDS  = 20    # drop chunks shorter than this
OVERLAP_SENTENCES = 1    # sentences shared between consecutive PubMed chunks


@dataclass
class Chunk:
    # Content
    chunk_id:   str          # unique ID: "{article_uid}_chunk_{n}"
    text:       str          # the actual text the LLM will read as evidence

    # Source traceability — shown to user in EVIDENCE section
    source:     str          # "medlineplus" | "pubmed"
    url:        str          # link to original article
    title:      str          # article title
    section:    str          # section heading (MedlinePlus) or "Abstract" (PubMed)
    modality:   str          # "ct" | "mri" | "ultrasound" | "xray" | "nuclear" | "general"

    # Extra metadata for filtering / evaluation
    pmid:       str  = ""
    mesh_terms: list = field(default_factory=list)
    pub_year:   str  = ""
    journal:    str  = ""
    chunk_index: int = 0     # position within article (0-based)
    word_count:  int = 0

    def to_dict(self) -> dict:
        return asdict(self)


# ── Sentence splitter ─────────────────────────────────────────────────

def split_sentences(text: str) -> list[str]:
    """
    Split text into sentences without importing NLTK.
    Handles medical abbreviations: Mr., Dr., e.g., i.e., vs., Fig., al.
    Uses a regex that looks for sentence-ending punctuation followed by
    a capital letter, but not after known abbreviations.
    """
    # Protect known abbreviations from being split
    protected = re.sub(
        r'\b(Mr|Mrs|Dr|Prof|vs|Fig|et al|e\.g|i\.e|approx|dept|vol|no)\.',
        lambda m: m.group(0).replace('.', '<DOT>'),
        text
    )
    # Split on ". " or "? " or "! " followed by capital letter or digit
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9])', protected)
    # Restore protected dots and clean up
    sentences = [p.replace('<DOT>', '.').strip() for p in parts if p.strip()]
    return sentences


# ── Window-based splitting for long texts ────────────────────────────

def split_into_windows(
    sentences: list[str],
    max_words: int = MAX_CHUNK_WORDS,
    overlap: int   = OVERLAP_SENTENCES,
) -> list[str]:
    """
    Group sentences into chunks of at most max_words words.
    Consecutive chunks share `overlap` sentences for context continuity.

    Example with overlap=1:
      sentences = [S1, S2, S3, S4, S5]
      chunk 0   = [S1, S2, S3]       (fits in max_words)
      chunk 1   = [S3, S4, S5]       ← S3 repeated as overlap
    """
    if not sentences:
        return []

    chunks   = []
    start    = 0

    while start < len(sentences):
        current_words = 0
        end = start

        # Add sentences until we hit the word limit
        while end < len(sentences):
            sentence_words = len(sentences[end].split())
            if current_words + sentence_words > max_words and end > start:
                break
            current_words += sentence_words
            end += 1

        chunk_text = " ".join(sentences[start:end]).strip()
        if chunk_text:
            chunks.append(chunk_text)

        # Move start forward, keeping `overlap` sentences from the end
        next_start = end - overlap
        if next_start <= start:
            next_start = start + 1   # guarantee progress — avoid infinite loop
        start = next_start

    return chunks


# ── MedlinePlus chunking ──────────────────────────────────────────────

def chunk_medlineplus(article: dict) -> list[Chunk]:
    """
    One chunk per section. If a section exceeds MAX_CHUNK_WORDS, split it
    into sentence windows (with overlap) and label each sub-chunk with
    the section heading + part number.

    This preserves semantic boundaries — "Risks" evidence never gets
    mixed with "How to prepare" evidence in the same chunk.
    """
    chunks = []
    uid    = article["uid"]
    meta   = {
        "source":   article["source"],
        "url":      article["url"],
        "title":    article["title"],
        "modality": article.get("modality", "ct"),
    }

    for sec in article.get("sections", []):
        heading = sec.get("heading", "General")
        text    = sec.get("text", "").strip()

        if not text:
            continue

        words = text.split()

        if len(words) <= MAX_CHUNK_WORDS:
            # Section fits in one chunk — keep it whole
            if len(words) >= MIN_CHUNK_WORDS:
                idx = len(chunks)
                chunks.append(Chunk(
                    chunk_id    = f"{uid}_chunk_{idx}",
                    text        = text,
                    section     = heading,
                    chunk_index = idx,
                    word_count  = len(words),
                    **meta,
                ))
        else:
            # Section too long — split by sentence windows
            sentences = split_sentences(text)
            windows   = split_into_windows(sentences, MAX_CHUNK_WORDS, OVERLAP_SENTENCES)

            for part_n, window_text in enumerate(windows):
                wc = len(window_text.split())
                if wc < MIN_CHUNK_WORDS:
                    continue
                idx = len(chunks)
                # Label: "Risks (part 1 of 3)" so the LLM knows it's partial
                section_label = (
                    f"{heading} (part {part_n+1} of {len(windows)})"
                    if len(windows) > 1 else heading
                )
                chunks.append(Chunk(
                    chunk_id    = f"{uid}_chunk_{idx}",
                    text        = window_text,
                    section     = section_label,
                    chunk_index = idx,
                    word_count  = wc,
                    **meta,
                ))

    return chunks


# ── PubMed chunking ───────────────────────────────────────────────────

def chunk_pubmed(article: dict) -> list[Chunk]:
    """
    Chunk a PubMed article, preferring full-text sections over abstract.

    If the article was enriched with PMC full-text sections, each section
    is chunked exactly like a MedlinePlus section (semantic boundaries
    preserved, with sentence-window splitting for long sections).

    Falls back to abstract-based sentence-window chunking when no
    full-text sections are available.
    """
    uid    = article["uid"]
    title  = article.get("title", "").strip()
    meta   = {
        "source":     article["source"],
        "url":        article["url"],
        "title":      title,
        "modality":   article.get("modality", "ct"),
        "pmid":       article.get("pmid", ""),
        "mesh_terms": article.get("mesh_terms", []),
        "pub_year":   article.get("pub_year", ""),
        "journal":    article.get("journal", ""),
    }

    # ── Path A: PMC full-text sections ───────────────────────────────
    sections = article.get("sections", [])
    if sections:
        chunks = []
        for sec in sections:
            heading = sec.get("heading", "Content")
            text    = sec.get("text", "").strip()
            if not text:
                continue
            words = text.split()

            if len(words) <= MAX_CHUNK_WORDS:
                if len(words) >= MIN_CHUNK_WORDS:
                    idx = len(chunks)
                    chunks.append(Chunk(
                        chunk_id    = f"{uid}_chunk_{idx}",
                        text        = text,
                        section     = heading,
                        chunk_index = idx,
                        word_count  = len(words),
                        **meta,
                    ))
            else:
                sentences = split_sentences(text)
                windows   = split_into_windows(sentences, MAX_CHUNK_WORDS, OVERLAP_SENTENCES)
                for part_n, window_text in enumerate(windows):
                    wc = len(window_text.split())
                    if wc < MIN_CHUNK_WORDS:
                        continue
                    idx = len(chunks)
                    section_label = (
                        f"{heading} (part {part_n+1} of {len(windows)})"
                        if len(windows) > 1 else heading
                    )
                    chunks.append(Chunk(
                        chunk_id    = f"{uid}_chunk_{idx}",
                        text        = window_text,
                        section     = section_label,
                        chunk_index = idx,
                        word_count  = wc,
                        **meta,
                    ))
        if chunks:
            return chunks

    # ── Path B: abstract only (fallback) ─────────────────────────────
    abstract = article.get("abstract", "").strip()
    if not abstract:
        return []

    # Prepend title so the first chunk always carries full context
    full_text = f"{title}. {abstract}" if title else abstract
    sentences = split_sentences(full_text)
    windows   = split_into_windows(sentences, MAX_CHUNK_WORDS, OVERLAP_SENTENCES)

    chunks = []
    for idx, window_text in enumerate(windows):
        wc = len(window_text.split())
        if wc < MIN_CHUNK_WORDS:
            continue
        chunks.append(Chunk(
            chunk_id    = f"{uid}_chunk_{idx}",
            text        = window_text,
            section     = "Abstract",
            chunk_index = idx,
            word_count  = wc,
            **meta,
        ))

    return chunks


# ── Main pipeline ─────────────────────────────────────────────────────

def build_chunks(
    corpus_path: Path,
    output_path: Path,
) -> list[Chunk]:
    """
    Read corpus_imaging.jsonl, chunk every article, write chunks_imaging.jsonl.

    Handles three source types:
      - medlineplus  → section-based chunking
      - kidshealth   → section-based chunking (same logic)
      - pubmed       → full-text sections when available, abstract fallback
    """
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus not found: {corpus_path}")

    total_articles = sum(1 for line in open(corpus_path, encoding="utf-8") if line.strip())
    print(f"\nChunking {total_articles} articles from {corpus_path.name}...")

    all_chunks  = []
    skipped     = 0
    stats: dict[str, int] = {}

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(corpus_path, encoding="utf-8") as f_in, \
         open(output_path, "w", encoding="utf-8") as f_out:

        for line in tqdm(f_in, total=total_articles, unit="article"):
            line = line.strip()
            if not line:
                continue
            try:
                article = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue

            source = article.get("source", "")

            if source in ("medlineplus", "kidshealth"):
                chunks = chunk_medlineplus(article)
            elif source == "pubmed":
                chunks = chunk_pubmed(article)
            else:
                skipped += 1
                continue

            for chunk in chunks:
                f_out.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
                all_chunks.append(chunk)
                stats[source] = stats.get(source, 0) + 1

    # ── Summary ──────────────────────────────────────────────────────
    word_counts = [c.word_count for c in all_chunks]
    word_counts_sorted = sorted(word_counts)
    n = len(all_chunks)

    print(f"\n{'='*55}")
    print(f"  CHUNKING COMPLETE")
    print(f"{'='*55}")
    print(f"  Total chunks:          {n}")
    print(f"  Articles skipped:      {skipped}")
    print()
    print(f"  By source:")
    for src, count in stats.items():
        print(f"    {src:<25} {count:>6} chunks")
    print()
    print(f"  Chunk word counts:")
    print(f"    Min:    {word_counts_sorted[0]}")
    print(f"    Median: {word_counts_sorted[n // 2]}")
    print(f"    Mean:   {round(sum(word_counts) / n)}")
    print(f"    Max:    {word_counts_sorted[-1]}")
    print()
    print(f"  Output: {output_path}")
    print(f"{'='*55}\n")

    return all_chunks


if __name__ == "__main__":
    from pathlib import Path
    corpus = Path("output/corpus_imaging.jsonl")
    output = Path("output/chunks_imaging.jsonl")
    build_chunks(corpus, output)
