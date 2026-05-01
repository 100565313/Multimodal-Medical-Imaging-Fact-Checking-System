"""
build_index.py — Runs the full Phase 2 pipeline in one command.

Usage:
    python build_index.py              # chunk + index everything
    python build_index.py --chunk-only # only run chunker
    python build_index.py --index-only # only run indexer (chunks must exist)
    python build_index.py --reset      # delete existing index and rebuild
    python build_index.py --test       # run retrieval test on existing index

This is the script you run after collecting the corpus.
Output:
    output/chunks_imaging.jsonl — chunked corpus (human-readable)
    output/chroma_db/           — vector database (ready for RAG)
"""

import argparse
import sys
import time
from pathlib import Path

CORPUS_FILE = Path("output/corpus_imaging.jsonl")
CHUNKS_FILE = Path("output/chunks_imaging.jsonl")
CHROMA_DIR  = Path("output/chroma_db")


def check_corpus():
    """Make sure the corpus exists before starting."""
    if not CORPUS_FILE.exists():
        print(f"\nERROR: Corpus not found at {CORPUS_FILE}")
        print("Run the collector first: python collector.py")
        sys.exit(1)
    lines = sum(1 for line in open(CORPUS_FILE, encoding="utf-8") if line.strip())
    print(f"Corpus: {CORPUS_FILE} ({lines} articles)")


def run_chunker():
    print("\n" + "─"*55)
    print("STEP 1 — CHUNKING")
    print("─"*55)
    from chunker import build_chunks
    chunks = build_chunks(CORPUS_FILE, CHUNKS_FILE)
    return chunks


def run_indexer(reset: bool = False):
    print("\n" + "─"*55)
    print("STEP 2 — EMBEDDING + INDEXING")
    print("─"*55)
    from indexer import load_chunks, build_vector_store, test_retrieval
    from sentence_transformers import SentenceTransformer
    from indexer import EMBEDDING_MODEL

    chunks = load_chunks(CHUNKS_FILE)
    model  = SentenceTransformer(EMBEDDING_MODEL)
    col    = build_vector_store(chunks, reset=reset)
    test_retrieval(col, model)
    return col


def run_test():
    print("\n" + "─"*55)
    print("RETRIEVAL TEST")
    print("─"*55)
    import chromadb
    from chromadb.config import Settings
    from sentence_transformers import SentenceTransformer
    from indexer import EMBEDDING_MODEL, COLLECTION_NAME, test_retrieval

    if not CHROMA_DIR.exists():
        print(f"ERROR: No index found at {CHROMA_DIR}")
        print("Run: python build_index.py")
        sys.exit(1)

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),
    )
    col   = client.get_collection(COLLECTION_NAME)
    model = SentenceTransformer(EMBEDDING_MODEL)
    print(f"Index loaded: {col.count()} vectors")
    test_retrieval(col, model)


def main():
    parser = argparse.ArgumentParser(
        description="Phase 2: Build RAG index from imaging corpus"
    )
    parser.add_argument("--chunk-only", action="store_true",
                        help="Only run chunker, skip indexing")
    parser.add_argument("--index-only", action="store_true",
                        help="Only run indexer, skip chunking")
    parser.add_argument("--reset", action="store_true",
                        help="Delete existing index and rebuild from scratch")
    parser.add_argument("--test", action="store_true",
                        help="Run retrieval test on existing index")
    args = parser.parse_args()

    t_total = time.time()

    if args.test:
        run_test()
        return

    check_corpus()

    if args.index_only:
        col = run_indexer(reset=args.reset)
    elif args.chunk_only:
        run_chunker()
    else:
        # Default: run everything
        run_chunker()
        col = run_indexer(reset=args.reset)

    elapsed = time.time() - t_total
    print(f"\nPhase 2 complete in {elapsed:.0f}s")
    print(f"  Chunks:      {CHUNKS_FILE}")
    print(f"  Vector DB:   {CHROMA_DIR.resolve()}")
    print(f"\nNext step: python rag_pipeline.py")


if __name__ == "__main__":
    main()
