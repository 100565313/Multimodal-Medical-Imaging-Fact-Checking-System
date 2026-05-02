"""
rag_pipeline.py — Core RAG pipeline for multimodal medical imaging fact-checking.

Main retrieval strategy:
- Detect modality from the claim.
- Retrieve candidates from MedlinePlus and PubMed separately.
- Merge and rerank candidates.
- Return the final top-K evidence chunks.

This avoids one source dominating the retrieval results.
"""

import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import chromadb
import ollama
from chromadb.config import Settings
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from prompts import (
    SYSTEM_PROMPT,
    build_user_prompt,
    parse_verdict_response,
    verdict_emoji,
)

load_dotenv(dotenv_path=Path(__file__).parent / ".env", override=True)

CHROMA_DIR = Path("output/chroma_db")
COLLECTION_NAME = "imaging_corpus"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 5
MIN_SCORE = 0.25

OLLAMA_URL = os.getenv("OLLAMA_URL", "https://yiyuan.tsc.uc3m.es")
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 2048


@dataclass
class FactCheckResult:
    claim: str
    verdict: str
    reasoning: str
    explanation: str
    evidence: list
    sources: list
    retrieved: list
    retrieval_scores: list
    latency_s: float
    raw_response: str

    def to_dict(self) -> dict:
        return asdict(self)

    def display(self) -> str:
        emoji = verdict_emoji(self.verdict)

        lines = [
            f"\n{'=' * 60}",
            f'  CLAIM: "{self.claim}"',
            f"{'=' * 60}",
            f"\n{emoji}  VERDICT: {self.verdict}",
            f"\nREASONING:\n{self.reasoning}",
            f"\nEXPLANATION:\n{self.explanation}",
        ]

        if self.evidence:
            lines.append("\nEVIDENCE:")
            for evidence in self.evidence:
                lines.append(f"  • {evidence}")

        if self.sources:
            lines.append("\nSOURCES:")
            for source in self.sources:
                lines.append(f"  • {source}")

        lines.append(f"\n[retrieved {len(self.retrieved)} chunks | {self.latency_s:.1f}s]")
        lines.append("=" * 60)

        return "\n".join(lines)


class FactCheckPipeline:
    def __init__(
        self,
        chroma_dir: Path = CHROMA_DIR,
        collection_name: str = COLLECTION_NAME,
        embedding_model: str = EMBEDDING_MODEL,
        ollama_url: str = OLLAMA_URL,
        ollama_api_key: str = OLLAMA_API_KEY,
        llm_model: str = LLM_MODEL,
        top_k: int = TOP_K,
        min_score: float = MIN_SCORE,
        verbose: bool = True,
    ):
        self.ollama_url = ollama_url.rstrip("/")
        self.ollama_api_key = ollama_api_key
        self.llm_model = llm_model
        self.top_k = top_k
        self.min_score = min_score
        self.verbose = verbose

        self._load_vector_store(chroma_dir, collection_name)
        self._load_embedding_model(embedding_model)

    def _load_vector_store(self, chroma_dir: Path, collection_name: str):
        if not chroma_dir.exists():
            raise FileNotFoundError(
                f"ChromaDB not found at {chroma_dir}.\n"
                "Run: python build_index.py --reset"
            )

        client = chromadb.PersistentClient(
            path=str(chroma_dir),
            settings=Settings(anonymized_telemetry=False),
        )

        self.collection = client.get_collection(collection_name)

        if self.verbose:
            print(f"Vector DB loaded: {self.collection.count()} chunks")

    def _load_embedding_model(self, model_name: str):
        if self.verbose:
            print(f"Loading embedding model: {model_name}...")

        self.embed_model = SentenceTransformer(model_name)

        if self.verbose:
            print("Embedding model ready.")

    # ─────────────────────────────────────────────────────────────
    # Modality detection
    # ─────────────────────────────────────────────────────────────

    def detect_modalities(self, claim: str) -> list[str]:
        claim_lower = claim.lower()

        patterns = {
            "ct": [
                r"\bct\b",
                r"\bct scan(s)?\b",
                r"\bcomputed tomography\b",
                r"\bcat scan(s)?\b",
            ],
            "mri": [
                r"\bmri\b",
                r"\bmri scan(s)?\b",
                r"\bmagnetic resonance\b",
                r"\bmagnetic resonance imaging\b",
            ],
            "ultrasound": [
                r"\bultrasound(s)?\b",
                r"\bultrasonography\b",
                r"\bsonography\b",
                r"\bsonogram(s)?\b",
                r"\bechocardiography\b",
                r"\bechocardiogram(s)?\b",
            ],
            "xray": [
                r"\bx[\-\s]?ray(s)?\b",
                r"\bxray(s)?\b",
                r"\bradiography\b",
                r"\bradiograph(s)?\b",
                r"\bmammography\b",
                r"\bfluoroscopy\b",
            ],
            "nuclear": [
                r"\bpet\b",
                r"\bpet scan(s)?\b",
                r"\bpet/ct\b",
                r"\bnuclear medicine\b",
                r"\bnuclear\b",
                r"\bscintigraphy\b",
                r"\bspect\b",
                r"\bradionuclide\b",
                r"\bpositron emission tomography\b",
                r"\bbone scan(s)?\b",
            ],
        }

        detected = []

        for modality, modality_patterns in patterns.items():
            for pattern in modality_patterns:
                if re.search(pattern, claim_lower):
                    detected.append(modality)
                    break

        return detected

    def modality_keywords(self, modality: str) -> list[str]:
        return {
            "ct": [
                "ct",
                "ct scan",
                "computed tomography",
                "cat scan",
                "tomography, x-ray computed",
                "x-ray computed",
            ],
            "mri": [
                "mri",
                "magnetic resonance",
                "magnetic resonance imaging",
            ],
            "ultrasound": [
                "ultrasound",
                "ultrasonography",
                "sonography",
                "sonogram",
                "echocardiography",
                "echocardiogram",
            ],
            "xray": [
                "x-ray",
                "x ray",
                "xray",
                "radiography",
                "radiograph",
                "mammography",
                "fluoroscopy",
            ],
            "nuclear": [
                "pet",
                "pet scan",
                "pet/ct",
                "nuclear",
                "nuclear medicine",
                "scintigraphy",
                "spect",
                "radionuclide",
                "positron emission tomography",
                "bone scan",
            ],
        }.get(modality, [])

    def chunk_mentions_modality(self, chunk: dict, modalities: list[str]) -> bool:
        if not modalities:
            return True

        text = " ".join([
            chunk.get("title", ""),
            chunk.get("section", ""),
            chunk.get("text", ""),
            str(chunk.get("mesh_terms", "")),
        ]).lower()

        for modality in modalities:
            for keyword in self.modality_keywords(modality):
                if re.search(rf"\b{re.escape(keyword)}\b", text):
                    return True

        return False

    # ─────────────────────────────────────────────────────────────
    # Retrieval
    # ─────────────────────────────────────────────────────────────

    def _encode_claim(self, claim: str) -> list[float]:
        return self.embed_model.encode(
            claim,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).tolist()

    def _build_where_filter(
        self,
        modality: str | None = None,
        source: str | None = None,
    ) -> dict | None:
        conditions = []

        if modality:
            conditions.append({"modality": modality})

        if source:
            conditions.append({"source": source})

        if not conditions:
            return None

        if len(conditions) == 1:
            return conditions[0]

        return {"$and": conditions}

    def _query_collection(
        self,
        query_vector: list[float],
        n_results: int,
        modality: str | None = None,
        source: str | None = None,
    ) -> list[dict]:
        where_filter = self._build_where_filter(modality=modality, source=source)

        try:
            results = self.collection.query(
                query_embeddings=[query_vector],
                n_results=n_results,
                include=["documents", "metadatas", "distances"],
                where=where_filter,
            )
        except Exception:
            return []

        candidates = []

        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        for doc, meta, dist in zip(docs, metas, dists):
            score = round(1 - dist, 4)

            if score < self.min_score:
                continue

            candidates.append({
                **meta,
                "text": doc,
                "score": score,
            })

        return candidates

    def _deduplicate_candidates(self, candidates: list[dict]) -> list[dict]:
        seen = set()
        unique = []

        for chunk in candidates:
            key = (
                chunk.get("url", ""),
                chunk.get("title", ""),
                chunk.get("section", ""),
                chunk.get("text", "")[:160],
            )

            if key in seen:
                continue

            seen.add(key)
            unique.append(chunk)

        return unique

    def _rerank_candidates(
        self,
        candidates: list[dict],
        modalities: list[str],
    ) -> list[dict]:
        reranked = []

        for chunk in candidates:
            if modalities and not self.chunk_mentions_modality(chunk, modalities):
                continue

            score = chunk.get("score", 0.0)
            boost = 0.0

            title = chunk.get("title", "").lower()
            section = chunk.get("section", "").lower()
            text = chunk.get("text", "").lower()

            for modality in modalities:
                for keyword in self.modality_keywords(modality):
                    escaped = re.escape(keyword)

                    if re.search(rf"\b{escaped}\b", title):
                        boost += 0.06

                    if re.search(rf"\b{escaped}\b", section):
                        boost += 0.03

                    if re.search(rf"\b{escaped}\b", text[:800]):
                        boost += 0.02

            chunk["rerank_score"] = score + boost
            reranked.append(chunk)

        return sorted(
            reranked,
            key=lambda x: x.get("rerank_score", x.get("score", 0)),
            reverse=True,
        )

    def _balanced_source_retrieval(
        self,
        query_vector: list[float],
        modalities: list[str],
        candidate_k: int,
    ) -> list[dict]:
        """
        Balanced retrieval by source.

        For each modality:
        - retrieve from MedlinePlus
        - retrieve from PubMed
        - also allow fallback full-source retrieval

        This avoids MedlinePlus dominating semi-technical queries and gives
        PubMed a fair chance without hard-coded technical keywords.
        """

        sources = ["medlineplus", "pubmed"]
        all_candidates = []

        # Case 1: no modality detected.
        # Query each source over the full corpus.
        if not modalities:
            for source in sources:
                all_candidates.extend(
                    self._query_collection(
                        query_vector=query_vector,
                        n_results=candidate_k,
                        modality=None,
                        source=source,
                    )
                )

            # Safety fallback: if source-specific retrieval returns nothing.
            if not all_candidates:
                all_candidates.extend(
                    self._query_collection(
                        query_vector=query_vector,
                        n_results=candidate_k,
                        modality=None,
                        source=None,
                    )
                )

            return self._deduplicate_candidates(all_candidates)

        # Case 2: one or more modalities detected.
        # Query each modality-source pair.
        for modality in modalities:
            for source in sources:
                all_candidates.extend(
                    self._query_collection(
                        query_vector=query_vector,
                        n_results=candidate_k,
                        modality=modality,
                        source=source,
                    )
                )

        # Fallback 1:
        # If modality-source retrieval is poor, query each modality without source.
        if len(all_candidates) < self.top_k:
            for modality in modalities:
                all_candidates.extend(
                    self._query_collection(
                        query_vector=query_vector,
                        n_results=candidate_k,
                        modality=modality,
                        source=None,
                    )
                )

        # Fallback 2:
        # If still poor, query each source without modality.
        if len(all_candidates) < self.top_k:
            for source in sources:
                all_candidates.extend(
                    self._query_collection(
                        query_vector=query_vector,
                        n_results=candidate_k,
                        modality=None,
                        source=source,
                    )
                )

        # Fallback 3:
        # Last resort: full corpus.
        if len(all_candidates) < self.top_k:
            all_candidates.extend(
                self._query_collection(
                    query_vector=query_vector,
                    n_results=candidate_k,
                    modality=None,
                    source=None,
                )
            )

        return self._deduplicate_candidates(all_candidates)

    def retrieve(self, claim: str) -> tuple[list[dict], list[float]]:
        query_vector = self._encode_claim(claim)
        modalities = self.detect_modalities(claim)

        if self.verbose:
            print(f"[retrieval] modalities: {modalities or 'none'}")

        candidate_k = max(self.top_k * 5, 25)

        raw_candidates = self._balanced_source_retrieval(
            query_vector=query_vector,
            modalities=modalities,
            candidate_k=candidate_k,
        )

        candidates = self._rerank_candidates(
            raw_candidates,
            modalities=modalities,
        )

        # If lexical modality filtering removed everything, do not fail.
        # Use raw candidates sorted by semantic similarity.
        if not candidates:
            candidates = sorted(
                raw_candidates,
                key=lambda x: x.get("score", 0),
                reverse=True,
            )

        selected = candidates[:self.top_k]
        scores = [chunk.get("score", 0.0) for chunk in selected]

        if self.verbose:
            print(f"[retrieval] {len(selected)} chunks retrieved")
            for chunk in selected:
                print(
                    f"  score={chunk.get('score', 0):.3f} | "
                    f"rerank={chunk.get('rerank_score', chunk.get('score', 0)):.3f} | "
                    f"{chunk.get('modality', '')} | "
                    f"{chunk.get('source', '')} | "
                    f"{chunk.get('title', '')[:55]} | "
                    f"{chunk.get('section', '')[:40]}"
                )

        return selected, scores

    # ─────────────────────────────────────────────────────────────
    # LLM generation
    # ─────────────────────────────────────────────────────────────

    def generate(self, claim: str, chunks: list[dict]) -> str:
        user_prompt = build_user_prompt(claim, chunks)

        headers = {}

        if self.ollama_api_key:
            headers["X-API-KEY"] = self.ollama_api_key
            headers["Authorization"] = f"Bearer {self.ollama_api_key}"

        client = ollama.Client(
            host=self.ollama_url,
            headers=headers if headers else None,
        )

        response = client.chat(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            options={
                "temperature": LLM_TEMPERATURE,
                "num_predict": LLM_MAX_TOKENS,
            },
            think=False,
        )

        return response["message"]["content"]

    def verify(self, claim: str) -> FactCheckResult:
        if not claim or not claim.strip():
            raise ValueError("Claim cannot be empty.")

        t_start = time.time()

        if self.verbose:
            print(f"\nVerifying: {claim}")

        chunks, scores = self.retrieve(claim)
        raw_response = self.generate(claim, chunks)
        parsed = parse_verdict_response(raw_response)

        latency = round(time.time() - t_start, 2)

        return FactCheckResult(
            claim=claim,
            verdict=parsed["verdict"],
            reasoning=parsed["reasoning"],
            explanation=parsed["explanation"],
            evidence=parsed["evidence"],
            sources=parsed["sources"],
            retrieved=chunks,
            retrieval_scores=scores,
            latency_s=latency,
            raw_response=raw_response,
        )

    def verify_batch(self, claims: list[str]) -> list[FactCheckResult]:
        results = []

        for i, claim in enumerate(claims, 1):
            print(f"\n[{i}/{len(claims)}] Processing...")
            result = self.verify(claim)
            results.append(result)
            print(result.display())

        return results


if __name__ == "__main__":
    pipeline = FactCheckPipeline(verbose=True)

    test_claims = [
        "CT scans use ionizing radiation.",
        "MRI scans use ionizing radiation just like CT scans.",
        "Ultrasound uses sound waves to create images.",
        "X-rays use magnetic fields.",
        "PET scans use radioactive tracers.",
        "In CT imaging, water is used as a reference with value 0, and air has a value close to -1000.",
    ]

    for claim in test_claims:
        result = pipeline.verify(claim)
        print(result.display())