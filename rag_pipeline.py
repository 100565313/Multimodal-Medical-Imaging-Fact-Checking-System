"""
rag_pipeline.py — Core RAG pipeline for medical CT fact-checking.

Flow for each claim:
  1. Encode the claim as a vector (same model used for indexing)
  2. Query ChromaDB for the top-K most similar chunks
  3. Build the CoT prompt (system + user with evidence)
  4. Call the LLM via Ollama (OpenAI-compatible endpoint)
  5. Parse and return the structured verdict

Connection: uses the UC3M department Ollama server, same as the
course notebook (prompting_rag_dspy.ipynb).
"""

import os
import time
import json
from pathlib import Path
from dataclasses import dataclass, asdict

from dotenv import load_dotenv
load_dotenv(override=True)

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import requests
import ollama

from prompts import (
    SYSTEM_PROMPT,
    build_user_prompt,
    parse_verdict_response,
    verdict_emoji,
)

# ── Configuration ─────────────────────────────────────────────────────

# ChromaDB settings — must match what indexer.py used
CHROMA_DIR      = Path("output/chroma_db")
COLLECTION_NAME = "imaging_corpus"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Retrieval settings
TOP_K           = 5     # number of chunks to retrieve per claim
MIN_SCORE       = 0.25  # minimum cosine similarity (below = likely irrelevant)
                        # cosine distance in Chroma: score = 1 - distance

# LLM settings — UC3M Ollama server
# Same URL and model as in prompting_rag_dspy.ipynb
OLLAMA_URL      = os.getenv("OLLAMA_URL", "https://yiyuan.tsc.uc3m.es")
OLLAMA_API_KEY  = os.getenv("OLLAMA_API_KEY", "")   # set in .env if needed
LLM_MODEL       = os.getenv("LLM_MODEL", "qwen3:8b")
LLM_TEMPERATURE = 0.0   # deterministic — fact-checking must be reproducible
LLM_MAX_TOKENS  = 2048

# ── Result dataclass ──────────────────────────────────────────────────

@dataclass
class FactCheckResult:
    """Complete result of a fact-check operation."""
    claim:          str
    verdict:        str          # TRUE | FALSE | NOT ENOUGH INFORMATION | PARSE_ERROR
    reasoning:      str          # CoT reasoning steps
    explanation:    str          # summary paragraph
    evidence:       list         # evidence bullet strings
    sources:        list         # source strings
    retrieved:      list         # raw retrieved chunks (for debugging/UI)
    retrieval_scores: list       # similarity scores for retrieved chunks
    latency_s:      float        # total wall-clock time in seconds
    raw_response:   str          # unmodified LLM output

    def to_dict(self) -> dict:
        return asdict(self)

    def display(self) -> str:
        """Human-readable summary for terminal output."""
        emoji = verdict_emoji(self.verdict)
        lines = [
            f"\n{'='*60}",
            f"  CLAIM: \"{self.claim}\"",
            f"{'='*60}",
            f"\n{emoji}  VERDICT: {self.verdict}",
            f"\nREASONING:\n{self.reasoning}",
            f"\nEXPLANATION:\n{self.explanation}",
        ]
        if self.evidence:
            lines.append("\nEVIDENCE:")
            for e in self.evidence:
                lines.append(f"  • {e}")
        if self.sources:
            lines.append("\nSOURCES:")
            for s in self.sources:
                lines.append(f"  • {s}")
        lines.append(f"\n[retrieved {len(self.retrieved)} chunks | {self.latency_s:.1f}s]")
        lines.append("="*60)
        return "\n".join(lines)


# ── Pipeline class ────────────────────────────────────────────────────

class FactCheckPipeline:
    """
    End-to-end RAG fact-checking pipeline.

    Usage:
        pipeline = FactCheckPipeline()
        result = pipeline.verify("CT scans do not use radiation.")
        print(result.display())
    """

    def __init__(
        self,
        chroma_dir:      Path  = CHROMA_DIR,
        collection_name: str   = COLLECTION_NAME,
        embedding_model: str   = EMBEDDING_MODEL,
        ollama_url:      str   = OLLAMA_URL,
        ollama_api_key:  str   = OLLAMA_API_KEY,
        llm_model:       str   = LLM_MODEL,
        top_k:           int   = TOP_K,
        min_score:       float = MIN_SCORE,
        verbose:         bool  = True,
    ):
        self.ollama_url     = ollama_url.rstrip("/")
        self.ollama_api_key = ollama_api_key
        self.llm_model      = llm_model
        self.top_k          = top_k
        self.min_score      = min_score
        self.verbose        = verbose

        self._load_vector_store(chroma_dir, collection_name)
        self._load_embedding_model(embedding_model)

    def _load_vector_store(self, chroma_dir: Path, collection_name: str):
        """Connect to the existing ChromaDB collection."""
        if not chroma_dir.exists():
            raise FileNotFoundError(
                f"ChromaDB not found at {chroma_dir}.\n"
                "Run: python build_index.py"
            )
        client = chromadb.PersistentClient(
            path=str(chroma_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        self.collection = client.get_collection(collection_name)
        n = self.collection.count()
        if self.verbose:
            print(f"Vector store loaded: {n} chunks in '{collection_name}'")

    def _load_embedding_model(self, model_name: str):
        """Load the embedding model (same one used for indexing)."""
        if self.verbose:
            print(f"Loading embedding model: {model_name}...")
        self.embed_model = SentenceTransformer(model_name)
        if self.verbose:
            print("Embedding model ready.")

    # ── Step 1: Retrieve ──────────────────────────────────────────────

    def retrieve(self, claim: str) -> tuple[list[dict], list[float]]:
        """
        Encode the claim and retrieve the top-K most similar chunks.

        Returns:
            chunks: list of chunk metadata dicts
            scores: list of similarity scores (0 to 1, higher = more similar)
        """
        # Encode the claim using the same model as the index
        query_vector = self.embed_model.encode(
            claim,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).tolist()

        # Query ChromaDB
        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=self.top_k,
            include=["documents", "metadatas", "distances"],
        )

        chunks = []
        scores = []

        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            # Convert cosine distance → similarity score
            score = round(1 - dist, 4)

            # Filter out chunks below the minimum relevance threshold
            if score < self.min_score:
                if self.verbose:
                    print(f"  [retrieval] Dropped chunk (score={score:.3f} < {self.min_score})")
                continue

            chunk = {**meta, "text": doc, "score": score}
            chunks.append(chunk)
            scores.append(score)

        if self.verbose:
            print(f"  [retrieval] {len(chunks)} chunks retrieved "
                  f"(scores: {[f'{s:.3f}' for s in scores]})")

        return chunks, scores

# ── Step 2: Generate ──────────────────────────────────────────────

    def generate(self, claim: str, chunks: list[dict]) -> str:
        user_prompt = build_user_prompt(claim, chunks)

        # Prepare headers only if API key exists
        headers = {}
        if self.ollama_api_key:
            headers["X-API-KEY"] = self.ollama_api_key

        client = ollama.Client(
            host=self.ollama_url,
            headers=headers if headers else None,
        )

        response = client.chat(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_prompt},
            ],
            options={
                "temperature": LLM_TEMPERATURE,
                "num_predict": LLM_MAX_TOKENS,
            },
            think=False,   # desactiva el thinking mode de qwen3
        )

        return response["message"]["content"]

    # ── Step 3: Verify (full pipeline) ────────────────────────────────

    def verify(self, claim: str) -> FactCheckResult:
        """
        Run the complete fact-checking pipeline for a single claim.

        Args:
            claim: The medical claim to verify (plain English string).

        Returns:
            FactCheckResult with verdict, reasoning, evidence, and sources.
        """
        if not claim or not claim.strip():
            raise ValueError("Claim cannot be empty.")

        t_start = time.time()

        if self.verbose:
            print(f"\nVerifying: \"{claim}\"")

        # Step 1 — Retrieve relevant chunks
        chunks, scores = self.retrieve(claim)

        # Step 2 — Generate verdict with CoT
        raw_response = self.generate(claim, chunks)

        # Step 3 — Parse structured output
        parsed = parse_verdict_response(raw_response)

        latency = round(time.time() - t_start, 2)

        return FactCheckResult(
            claim             = claim,
            verdict           = parsed["verdict"],
            reasoning         = parsed["reasoning"],
            explanation       = parsed["explanation"],
            evidence          = parsed["evidence"],
            sources           = parsed["sources"],
            retrieved         = chunks,
            retrieval_scores  = scores,
            latency_s         = latency,
            raw_response      = raw_response,
        )

    def verify_batch(self, claims: list[str]) -> list[FactCheckResult]:
        """
        Verify multiple claims sequentially.
        Useful for evaluation — processes a test set and returns all results.
        """
        results = []
        for i, claim in enumerate(claims, 1):
            print(f"\n[{i}/{len(claims)}] Processing...")
            result = self.verify(claim)
            results.append(result)
            print(result.display())
        return results


# ── Quick test ────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Load .env if present (for OLLAMA_API_KEY)
    try:
        from dotenv import load_dotenv
        load_dotenv()
    except ImportError:
        pass

    pipeline = FactCheckPipeline(verbose=True)

    # Test claims — one TRUE, one FALSE, one ambiguous
    test_claims = [
        "CT scans use ionizing radiation to produce images.",
        "CT scans are completely safe and do not use any radiation.",
        "CT scans can diagnose all types of cancer with 100% accuracy.",
    ]

    for claim in test_claims:
        result = pipeline.verify(claim)
        print(result.display())
