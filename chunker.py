"""
chunker.py — Splits corpus articles into RAG-ready chunks.

Main changes:
- Every chunk text now includes title + section + source context.
- This improves embeddings because the vector contains the semantic context.
- Works with both MedlinePlus and PubMed because all articles have sections.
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


MAX_CHUNK_WORDS = 280
MIN_CHUNK_WORDS = 15
OVERLAP_SENTENCES = 3


@dataclass
class Chunk:
    chunk_id: str
    text: str

    source: str
    url: str
    title: str
    section: str
    modality: str

    pmid: str = ""
    mesh_terms: list = field(default_factory=list)
    pub_year: str = ""
    journal: str = ""
    chunk_index: int = 0
    word_count: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


def clean_text(text: str) -> str:
    if not text:
        return ""

    text = text.replace("\u2028", " ")
    text = text.replace("\u2029", " ")
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def build_chunk_text(title: str, section: str, body: str, source: str, modality: str) -> str:
    """
    The embedding text should contain context, not only the raw section body.
    This helps retrieval because headings like RISKS / PREPARATION / RESULTS
    are semantically meaningful.
    """
    parts = []

    if title:
        parts.append(f"Title: {title}")

    if section:
        parts.append(f"Section: {section}")

    if modality:
        parts.append(f"Modality: {modality}")

    if source:
        parts.append(f"Source: {source}")

    parts.append(f"Text: {body}")

    return "\n".join(parts)


def split_long_text_by_words(text: str, max_words: int = MAX_CHUNK_WORDS) -> list[str]:
    words = text.split()

    if len(words) <= max_words:
        return [text]

    pieces = []

    for start in range(0, len(words), max_words):
        piece = " ".join(words[start:start + max_words]).strip()
        if piece:
            pieces.append(piece)

    return pieces


def split_sentences(text: str) -> list[str]:
    if not text:
        return []

    protected = re.sub(
        r'\b(Mr|Mrs|Ms|Dr|Prof|vs|Fig|Figs|et al|e\.g|i\.e|approx|dept|vol|no|Ref|Eq)\.',
        lambda m: m.group(0).replace('.', '<DOT>'),
        text,
    )

    raw_sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z0-9])', protected)

    sentences = []

    for sent in raw_sentences:
        sent = sent.replace('<DOT>', '.').strip()

        if not sent:
            continue

        if len(sent.split()) > MAX_CHUNK_WORDS:
            sentences.extend(split_long_text_by_words(sent, MAX_CHUNK_WORDS))
        else:
            sentences.append(sent)

    return sentences


def split_into_windows(
    sentences: list[str],
    max_words: int = MAX_CHUNK_WORDS,
    overlap: int = OVERLAP_SENTENCES,
) -> list[str]:
    if not sentences:
        return []

    chunks = []
    start = 0

    while start < len(sentences):
        current_words = 0
        end = start

        while end < len(sentences):
            sentence_words = len(sentences[end].split())

            if current_words + sentence_words > max_words and end > start:
                break

            current_words += sentence_words
            end += 1

        chunk_text = clean_text(" ".join(sentences[start:end]))

        if chunk_text:
            if len(chunk_text.split()) > max_words:
                chunks.extend(split_long_text_by_words(chunk_text, max_words))
            else:
                chunks.append(chunk_text)

        next_start = end - overlap

        if next_start <= start:
            next_start = start + 1

        start = next_start

    return chunks


def chunk_sections(article: dict, sections: list[dict], meta: dict) -> list[Chunk]:
    chunks = []
    uid = article["uid"]

    title = meta.get("title", "")
    source = meta.get("source", "")
    modality = meta.get("modality", "")

    for sec in sections:
        heading = sec.get("heading", "General")
        body_text = clean_text(sec.get("text", ""))

        if not body_text:
            continue

        words = body_text.split()

        if len(words) < MIN_CHUNK_WORDS:
            continue

        if len(words) <= MAX_CHUNK_WORDS:
            idx = len(chunks)
            final_text = build_chunk_text(
                title=title,
                section=heading,
                body=body_text,
                source=source,
                modality=modality,
            )

            chunks.append(Chunk(
                chunk_id=f"{uid}_chunk_{idx}",
                text=final_text,
                section=heading,
                chunk_index=idx,
                word_count=len(final_text.split()),
                **meta,
            ))

        else:
            sentences = split_sentences(body_text)
            windows = split_into_windows(
                sentences,
                max_words=MAX_CHUNK_WORDS,
                overlap=OVERLAP_SENTENCES,
            )

            for part_n, window_body in enumerate(windows):
                if len(window_body.split()) < MIN_CHUNK_WORDS:
                    continue

                idx = len(chunks)

                section_label = (
                    f"{heading} (part {part_n + 1} of {len(windows)})"
                    if len(windows) > 1
                    else heading
                )

                final_text = build_chunk_text(
                    title=title,
                    section=section_label,
                    body=window_body,
                    source=source,
                    modality=modality,
                )

                chunks.append(Chunk(
                    chunk_id=f"{uid}_chunk_{idx}",
                    text=final_text,
                    section=section_label,
                    chunk_index=idx,
                    word_count=len(final_text.split()),
                    **meta,
                ))

    return chunks


def chunk_article(article: dict) -> list[Chunk]:
    source = article.get("source", "")
    title = article.get("title", "").strip()

    meta = {
        "source": source,
        "url": article.get("url", ""),
        "title": title,
        "modality": article.get("modality", "general"),
        "pmid": article.get("pmid", ""),
        "mesh_terms": article.get("mesh_terms", []),
        "pub_year": article.get("pub_year", ""),
        "journal": article.get("journal", ""),
    }

    sections = article.get("sections", [])

    if not sections:
        abstract = clean_text(article.get("abstract", ""))
        if not abstract:
            return []

        sections = [{
            "heading": "ABSTRACT",
            "text": abstract,
        }]

    return chunk_sections(article, sections, meta)


def build_chunks(corpus_path: Path, output_path: Path) -> list[Chunk]:
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus not found: {corpus_path}")

    total_articles = sum(
        1 for line in open(corpus_path, encoding="utf-8")
        if line.strip()
    )

    print(f"\nChunking {total_articles} articles from {corpus_path.name}...")

    all_chunks = []
    skipped = 0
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

            chunks = chunk_article(article)

            if not chunks:
                skipped += 1
                continue

            source = article.get("source", "unknown")

            for chunk in chunks:
                f_out.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
                all_chunks.append(chunk)
                stats[source] = stats.get(source, 0) + 1

    if not all_chunks:
        print("\nNo chunks were generated.")
        return []

    word_counts = [c.word_count for c in all_chunks]
    word_counts_sorted = sorted(word_counts)
    n = len(all_chunks)

    print(f"\n{'=' * 55}")
    print("  CHUNKING COMPLETE")
    print(f"{'=' * 55}")
    print(f"  Total chunks:          {n}")
    print(f"  Articles skipped:      {skipped}")
    print()
    print("  By source:")
    for src, count in stats.items():
        print(f"    {src:<25} {count:>6} chunks")
    print()
    print("  Chunk word counts:")
    print(f"    Min:    {word_counts_sorted[0]}")
    print(f"    Median: {word_counts_sorted[n // 2]}")
    print(f"    Mean:   {round(sum(word_counts) / n)}")
    print(f"    Max:    {word_counts_sorted[-1]}")
    print()
    print(f"  Output: {output_path}")
    print(f"{'=' * 55}\n")

    return all_chunks


if __name__ == "__main__":
    corpus = Path("output/corpus_imaging.jsonl")
    output = Path("output/chunks_imaging.jsonl")
    build_chunks(corpus, output)