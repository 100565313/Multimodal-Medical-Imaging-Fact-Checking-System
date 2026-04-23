"""
indexer.py — Generates embeddings and builds the ChromaDB vector store.

Takes chunks_imaging.jsonl as input and produces a persistent Chroma database
at output/chroma_db/ ready for semantic search.

Steps:
  1. Load all chunks from JSONL
  2. Load the embedding model (sentence-transformers)
  3. Encode chunks in batches (shows progress)
  4. Store vectors + metadata in ChromaDB

Why all-MiniLM-L6-v2:
  - 384 dimensions — fast on CPU, small footprint
  - Trained on 1B+ sentence pairs — strong semantic understanding
  - Medical terminology (CT, radiation, contrast, MRI) is well represented
  - Easy to swap for a better model later — just re-run this script
"""

import json
import time
from pathlib import Path

from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

# ── Configuration ─────────────────────────────────────────────────────
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_DIR      = Path("output/chroma_db")
CHUNKS_FILE     = Path("output/chunks_imaging.jsonl")
COLLECTION_NAME = "imaging_corpus"
BATCH_SIZE      = 64    # chunks per embedding batch
                        # higher = faster but more RAM; 64 is safe for 8GB RAM


# ── Load chunks ───────────────────────────────────────────────────────

def load_chunks(path: Path) -> list[dict]:
    """Load all chunks from JSONL. Returns list of dicts."""
    if not path.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {path}\n"
            f"Run chunker.py first: python chunker.py"
        )
    chunks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    chunks.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    print(f"Loaded {len(chunks)} chunks from {path.name}")
    return chunks


# ── Build ChromaDB collection ─────────────────────────────────────────

def build_vector_store(
    chunks: list[dict],
    model_name: str   = EMBEDDING_MODEL,
    chroma_dir: Path  = CHROMA_DIR,
    collection: str   = COLLECTION_NAME,
    batch_size: int   = BATCH_SIZE,
    reset: bool       = False,
) -> chromadb.Collection:
    """
    Encode all chunks and store them in ChromaDB.

    Parameters:
        chunks      — list of chunk dicts from JSONL
        model_name  — HuggingFace model for embeddings
        chroma_dir  — directory to persist the database
        collection  — name of the Chroma collection
        batch_size  — how many chunks to embed at once
        reset       — if True, delete existing collection first

    Returns the Chroma collection object.
    """

    # ── Step 1: Load embedding model ──────────────────────────────────
    print(f"\nLoading embedding model: {model_name}")
    print("(First run downloads ~90 MB — subsequent runs load from cache)")
    t0 = time.time()
    model = SentenceTransformer(model_name)
    print(f"Model loaded in {time.time()-t0:.1f}s")

    # ── Step 2: Connect to ChromaDB ───────────────────────────────────
    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(chroma_dir),
        settings=Settings(anonymized_telemetry=False),
    )

    # Handle reset or existing collection
    if reset:
        try:
            client.delete_collection(collection)
            print(f"Deleted existing collection '{collection}'")
        except Exception:
            pass

    # Get or create collection
    # Distance function: cosine similarity (best for normalized embeddings)
    col = client.get_or_create_collection(
        name=collection,
        metadata={"hnsw:space": "cosine"},
    )

    # Check how many chunks are already indexed (supports resume)
    already_indexed = col.count()
    if already_indexed > 0 and not reset:
        print(f"Collection already has {already_indexed} chunks.")
        # Find which chunk_ids are already in the DB
        existing = set(col.get(include=[])["ids"])
        chunks_to_index = [c for c in chunks if c["chunk_id"] not in existing]
        print(f"New chunks to index: {len(chunks_to_index)}")
        if not chunks_to_index:
            print("Nothing to do — all chunks already indexed.")
            return col
    else:
        chunks_to_index = chunks
        existing = set()

    # ── Step 3: Encode + store in batches ─────────────────────────────
    print(f"\nEncoding and indexing {len(chunks_to_index)} chunks...")
    print(f"Batch size: {batch_size} | Estimated time: "
          f"~{len(chunks_to_index) // batch_size // 4 + 1} min on CPU\n")

    total_indexed = 0
    t_start = time.time()

    for batch_start in tqdm(
        range(0, len(chunks_to_index), batch_size),
        desc="Indexing",
        unit="batch",
    ):
        batch = chunks_to_index[batch_start : batch_start + batch_size]

        # Extract text for embedding
        texts = [c["text"] for c in batch]

        # Generate embeddings
        # convert_to_numpy=True is faster than PyTorch tensors for storage
        embeddings = model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,   # cosine similarity works best normalised
        ).tolist()

        # Prepare metadata for ChromaDB
        # Chroma only accepts str, int, float, bool — no lists
        # So we join mesh_terms list into a string
        metadatas = []
        for c in batch:
            metadatas.append({
                "source":    c["source"],
                "url":       c["url"],
                "title":     c["title"],
                "section":   c["section"],
                "modality":  c["modality"],
                "pmid":      c.get("pmid", ""),
                "pub_year":  c.get("pub_year", ""),
                "journal":   c.get("journal", ""),
                # Convert list → comma-separated string
                "mesh_terms": ", ".join(c.get("mesh_terms", [])),
                "word_count": c.get("word_count", 0),
            })

        ids = [c["chunk_id"] for c in batch]

        # Add to ChromaDB
        col.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

        total_indexed += len(batch)

    elapsed = time.time() - t_start
    print(f"\nDone! Indexed {total_indexed} chunks in {elapsed:.1f}s "
          f"({total_indexed/elapsed:.0f} chunks/sec)")

    return col


# ── Quick search test ─────────────────────────────────────────────────

def test_retrieval(col: chromadb.Collection, model: SentenceTransformer = None):
    """
    Run a few test queries to verify the index works correctly.
    This is a sanity check — not an evaluation.
    """
    if model is None:
        model = SentenceTransformer(EMBEDDING_MODEL)

    test_queries = [
        "Does CT scan use radiation?",
        "How should a patient prepare for a CT scan?",
        "What is the sensitivity of CT for pulmonary embolism?",
        "Are CT scans safe during pregnancy?",
    ]

    print("\n" + "="*55)
    print("  RETRIEVAL SANITY CHECK")
    print("="*55)

    for query in test_queries:
        query_vec = model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).tolist()

        results = col.query(
            query_embeddings=[query_vec],
            n_results=2,
            include=["documents", "metadatas", "distances"],
        )

        print(f"\nQuery: \"{query}\"")
        for i, (doc, meta, dist) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )):
            similarity = 1 - dist   # cosine distance → similarity
            print(f"  [{i+1}] score={similarity:.3f} | "
                  f"{meta['source']} | {meta['title'][:45]}")
            print(f"       section: {meta['section']}")
            print(f"       text: {doc[:100]}...")

    print("\n" + "="*55)


# ── Entry point ───────────────────────────────────────────────────────

if __name__ == "__main__":
    # Load chunks
    chunks = load_chunks(CHUNKS_FILE)

    # Build vector store
    model = SentenceTransformer(EMBEDDING_MODEL)
    col   = build_vector_store(chunks, reset=False)

    # Sanity check
    test_retrieval(col, model)

    print(f"\nVector store ready at: {CHROMA_DIR.resolve()}")
    print(f"Total vectors stored:  {col.count()}")
    print("\nNext step: python rag_pipeline.py")
