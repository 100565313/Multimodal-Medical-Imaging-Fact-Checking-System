"""
indexer.py — Generates embeddings and builds the ChromaDB vector store.
"""

import json
import time
from pathlib import Path

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHROMA_DIR = Path("output/chroma_db")
CHUNKS_FILE = Path("output/chunks_imaging.jsonl")
COLLECTION_NAME = "imaging_corpus"
BATCH_SIZE = 64


def load_chunks(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {path}\n"
            "Run first: python chunker.py"
        )

    chunks = []

    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            try:
                chunks.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    print(f"Loaded {len(chunks)} chunks from {path.name}")
    return chunks


def build_vector_store(
    chunks: list[dict],
    model_name: str = EMBEDDING_MODEL,
    chroma_dir: Path = CHROMA_DIR,
    collection: str = COLLECTION_NAME,
    batch_size: int = BATCH_SIZE,
    reset: bool = False,
) -> chromadb.Collection:

    print(f"\nLoading embedding model: {model_name}")
    t0 = time.time()
    model = SentenceTransformer(model_name)
    print(f"Model loaded in {time.time() - t0:.1f}s")

    chroma_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(chroma_dir),
        settings=Settings(anonymized_telemetry=False),
    )

    if reset:
        try:
            client.delete_collection(collection)
            print(f"Deleted existing collection '{collection}'")
        except Exception:
            pass

    col = client.get_or_create_collection(
        name=collection,
        metadata={"hnsw:space": "cosine"},
    )

    already_indexed = col.count()

    if already_indexed > 0 and not reset:
        print(f"Collection already has {already_indexed} chunks.")
        existing = set(col.get(include=[])["ids"])
        chunks_to_index = [
            chunk for chunk in chunks
            if chunk["chunk_id"] not in existing
        ]
        print(f"New chunks to index: {len(chunks_to_index)}")

        if not chunks_to_index:
            print("Nothing to do — all chunks already indexed.")
            return col

    else:
        chunks_to_index = chunks

    print(f"\nEncoding and indexing {len(chunks_to_index)} chunks...")
    print(f"Batch size: {batch_size}")

    total_indexed = 0
    t_start = time.time()

    for batch_start in tqdm(
        range(0, len(chunks_to_index), batch_size),
        desc="Indexing",
        unit="batch",
    ):
        batch = chunks_to_index[batch_start:batch_start + batch_size]

        texts = [chunk["text"] for chunk in batch]

        embeddings = model.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
        ).tolist()

        metadatas = []

        for chunk in batch:
            metadatas.append({
                "source": chunk.get("source", ""),
                "url": chunk.get("url", ""),
                "title": chunk.get("title", ""),
                "section": chunk.get("section", ""),
                "modality": chunk.get("modality", "general"),
                "pmid": chunk.get("pmid", ""),
                "pub_year": chunk.get("pub_year", ""),
                "journal": chunk.get("journal", ""),
                "mesh_terms": ", ".join(chunk.get("mesh_terms", [])),
                "word_count": chunk.get("word_count", 0),
            })

        ids = [chunk["chunk_id"] for chunk in batch]

        col.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )

        total_indexed += len(batch)

    elapsed = time.time() - t_start

    print(
        f"\nDone. Indexed {total_indexed} chunks in {elapsed:.1f}s "
        f"({total_indexed / elapsed:.0f} chunks/s)"
    )

    return col


def test_retrieval(col: chromadb.Collection, model: SentenceTransformer = None):
    if model is None:
        model = SentenceTransformer(EMBEDDING_MODEL)

    test_queries = [
        "Do CT scans use ionizing radiation?",
        "Does MRI use magnetic fields instead of ionizing radiation?",
        "Does ultrasound use sound waves?",
        "Can mammography detect breast cancer?",
        "What is PET scan used for?",
    ]

    print("\n" + "=" * 60)
    print("  MULTIMODAL RETRIEVAL SANITY CHECK")
    print("=" * 60)

    for query in test_queries:
        query_vec = model.encode(
            query,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).tolist()

        results = col.query(
            query_embeddings=[query_vec],
            n_results=3,
            include=["documents", "metadatas", "distances"],
        )

        print(f"\nQuery: {query}")

        for i, (doc, meta, dist) in enumerate(zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        )):
            similarity = 1 - dist

            print(
                f"  [{i + 1}] score={similarity:.3f} | "
                f"{meta.get('modality', '')} | "
                f"{meta.get('source', '')} | "
                f"{meta.get('title', '')[:55]} | "
                f"{meta.get('section', '')[:35]}"
            )
            print(f"      {doc[:180].replace(chr(10), ' ')}...")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    chunks = load_chunks(CHUNKS_FILE)
    col = build_vector_store(chunks, reset=False)
    model = SentenceTransformer(EMBEDDING_MODEL)
    test_retrieval(col, model)

    print(f"\nVector store ready at: {CHROMA_DIR.resolve()}")
    print(f"Total vectors stored: {col.count()}")