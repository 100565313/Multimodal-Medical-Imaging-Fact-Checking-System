"""
rag_pipeline.py — Core RAG pipeline for multimodal medical imaging fact-checking.

Retrieval strategies supported:
- dense: ChromaDB semantic retrieval
- bm25: lexical BM25 retrieval over output/chunks_imaging.jsonl
- hybrid: dense + BM25, with score normalization and merge
- dense_rerank: dense retrieval + heuristic modality reranking
- bm25_rerank: BM25 retrieval + heuristic modality reranking
- hybrid_rerank: hybrid retrieval + heuristic modality reranking
"""

import json
import math
import os
import re
import time
from collections import Counter, defaultdict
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
from translation import (
    translate_claim_to_english,
    translate_answer_from_english,
    translate_list_from_english,
)


load_dotenv(dotenv_path=Path(__file__).parent / ".env", override=True)

CHROMA_DIR = Path("output/chroma_db")
CHUNKS_FILE = Path("output/chunks_imaging.jsonl")
COLLECTION_NAME = "imaging_corpus"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

TOP_K = 5
MIN_SCORE = 0.25

OLLAMA_URL = os.getenv("OLLAMA_URL", "https://yiyuan.tsc.uc3m.es")
OLLAMA_API_KEY = os.getenv("OLLAMA_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
LLM_TEMPERATURE = 0.0
LLM_MAX_TOKENS = 2048

VALID_RETRIEVAL_STRATEGIES = {
    "dense",
    "bm25",
    "hybrid",
    "dense_rerank",
    "bm25_rerank",
    "hybrid_rerank",
}


def compute_confidence_score(
    retrieval_scores: list[float],
    verdict: str,
    top_k: int = TOP_K,
) -> float:
    """
    Estimate verdict confidence from the retrieved evidence.

    This is not a calibrated probability. It is an evidence-based heuristic that
    combines the strongest retrieved chunk, the average quality of retrieved
    chunks, and the amount of evidence available. NEI is slightly penalized
    because it indicates that the corpus evidence was insufficient to verify
    the claim.
    """
    if verdict == "PARSE_ERROR" or not retrieval_scores:
        return 0.0

    clipped_scores = [max(0.0, min(float(score), 1.0)) for score in retrieval_scores]

    top_score = max(clipped_scores)
    avg_score = sum(clipped_scores) / len(clipped_scores)
    evidence_coverage = min(len(clipped_scores) / max(top_k, 1), 1.0)

    confidence = (0.55 * top_score) + (0.30 * avg_score) + (0.15 * evidence_coverage)

    if verdict == "NOT ENOUGH INFORMATION":
        confidence *= 0.75

    return round(max(0.0, min(confidence, 1.0)), 3)


@dataclass
class FactCheckResult:
    claim: str
    verdict: str
    reasoning: str
    explanation: str
    summary: str
    evidence: list
    sources: list
    retrieved: list
    retrieval_scores: list
    confidence_score: float
    latency_s: float
    raw_response: str

    # Multilingual metadata
    original_language: str = "en"
    translated_claim: str = ""
    was_translated: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    def display(self) -> str:
        emoji = verdict_emoji(self.verdict)

        lines = [
            f"\n{'=' * 60}",
            f'  CLAIM: "{self.claim}"',
        ]

        if self.was_translated:
            lines.append(f'  TRANSLATED CLAIM: "{self.translated_claim}"')
            lines.append(f"  LANGUAGE: {self.original_language}")

        lines.extend([
            f"{'=' * 60}",
            f"\n{emoji}  VERDICT: {self.verdict}",
            f"CONFIDENCE SCORE: {self.confidence_score:.3f}",
            f"\nREASONING:\n{self.reasoning}",
            f"\nEXPLANATION:\n{self.explanation}",
            f"\nEVIDENCE SUMMARY:\n{self.summary}",
        ])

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


class SimpleBM25:
    """Small BM25 implementation to avoid adding external dependencies."""

    def __init__(self, tokenized_corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.tokenized_corpus = tokenized_corpus
        self.k1 = k1
        self.b = b
        self.n_docs = len(tokenized_corpus)
        self.doc_len = [len(doc) for doc in tokenized_corpus]
        self.avgdl = sum(self.doc_len) / self.n_docs if self.n_docs else 0.0
        self.term_freqs = []
        self.doc_freqs = defaultdict(int)

        for doc in tokenized_corpus:
            tf = Counter(doc)
            self.term_freqs.append(tf)
            for term in tf:
                self.doc_freqs[term] += 1

        self.idf = {}
        for term, df in self.doc_freqs.items():
            self.idf[term] = math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        scores = []

        for i, tf in enumerate(self.term_freqs):
            score = 0.0
            dl = self.doc_len[i] or 1

            for term in query_tokens:
                if term not in tf:
                    continue

                freq = tf[term]
                numerator = freq * (self.k1 + 1)
                denominator = freq + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                score += self.idf.get(term, 0.0) * numerator / denominator

            scores.append(score)

        return scores


class FactCheckPipeline:
    def __init__(
        self,
        chroma_dir: Path = CHROMA_DIR,
        chunks_file: Path = CHUNKS_FILE,
        collection_name: str = COLLECTION_NAME,
        embedding_model: str = EMBEDDING_MODEL,
        ollama_url: str = OLLAMA_URL,
        ollama_api_key: str = OLLAMA_API_KEY,
        llm_model: str = LLM_MODEL,
        top_k: int = TOP_K,
        min_score: float = MIN_SCORE,
        retrieval_strategy: str = "dense",
        multilingual: bool = True,
        verbose: bool = True,
    ):
        if retrieval_strategy not in VALID_RETRIEVAL_STRATEGIES:
            raise ValueError(
                f"Unknown retrieval_strategy='{retrieval_strategy}'. "
                f"Valid options: {sorted(VALID_RETRIEVAL_STRATEGIES)}"
            )

        self.ollama_url = ollama_url.rstrip("/")
        self.ollama_api_key = ollama_api_key
        self.llm_model = llm_model
        self.top_k = top_k
        self.min_score = min_score
        self.retrieval_strategy = retrieval_strategy
        self.verbose = verbose
        self.multilingual = multilingual

        self._load_vector_store(chroma_dir, collection_name)
        self._load_embedding_model(embedding_model)

        if self.retrieval_strategy in {"bm25", "hybrid", "bm25_rerank", "hybrid_rerank"}:
            self._load_bm25_index(chunks_file)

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

    def _load_bm25_index(self, chunks_file: Path):
        if not chunks_file.exists():
            raise FileNotFoundError(
                f"Chunks file not found at {chunks_file}.\n"
                "Run: python build_index.py --chunk-only"
            )

        self.bm25_chunks = []

        with open(chunks_file, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                self.bm25_chunks.append(json.loads(line))

        tokenized = [self._tokenize(chunk.get("text", "")) for chunk in self.bm25_chunks]
        self.bm25 = SimpleBM25(tokenized)

        if self.verbose:
            print(f"BM25 index loaded: {len(self.bm25_chunks)} chunks")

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
                "ct", "ct scan", "computed tomography", "cat scan",
                "tomography, x-ray computed", "x-ray computed",
            ],
            "mri": [
                "mri", "magnetic resonance", "magnetic resonance imaging",
            ],
            "ultrasound": [
                "ultrasound", "ultrasonography", "sonography", "sonogram",
                "echocardiography", "echocardiogram", "doppler",
            ],
            "xray": [
                "x-ray", "x ray", "xray", "radiography", "radiograph",
                "mammography", "fluoroscopy",
            ],
            "nuclear": [
                "pet", "pet scan", "pet/ct", "nuclear", "nuclear medicine",
                "scintigraphy", "spect", "radionuclide",
                "positron emission tomography", "bone scan", "radioactive tracer",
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
    # Generic helpers
    # ─────────────────────────────────────────────────────────────

    def _tokenize(self, text: str) -> list[str]:
        return re.findall(r"[a-zA-Z0-9]+", text.lower())

    def _encode_claim(self, claim: str) -> list[float]:
        return self.embed_model.encode(
            claim,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).tolist()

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

    def _normalize_scores(self, candidates: list[dict], score_key: str, output_key: str) -> list[dict]:
        if not candidates:
            return []

        values = [chunk.get(score_key, 0.0) for chunk in candidates]
        max_score = max(values)
        min_score = min(values)

        for chunk in candidates:
            raw = chunk.get(score_key, 0.0)
            if max_score == min_score:
                chunk[output_key] = 1.0 if raw > 0 else 0.0
            else:
                chunk[output_key] = (raw - min_score) / (max_score - min_score)

        return candidates

    # ─────────────────────────────────────────────────────────────
    # Dense retrieval: ChromaDB
    # ─────────────────────────────────────────────────────────────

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
        where_filter = self._build_where_filter(
            modality=modality,
            source=source,
        )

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
            dense_score = round(1 - dist, 4)

            if dense_score < self.min_score:
                continue

            candidates.append({
                **meta,
                "text": doc,
                "dense_score": dense_score,
                "score": dense_score,
                "retrieval_method": "dense",
            })

        return candidates

    def _dense_retrieval(
        self,
        query_vector: list[float],
        modalities: list[str],
        candidate_k: int,
    ) -> list[dict]:
        sources = ["medlineplus", "pubmed"]
        all_candidates = []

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

            if not all_candidates:
                all_candidates.extend(
                    self._query_collection(
                        query_vector=query_vector,
                        n_results=candidate_k,
                        modality=None,
                        source=None,
                    )
                )

            candidates = self._deduplicate_candidates(all_candidates)
            return sorted(candidates, key=lambda x: x.get("score", 0), reverse=True)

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

        if len(all_candidates) < self.top_k:
            all_candidates.extend(
                self._query_collection(
                    query_vector=query_vector,
                    n_results=candidate_k,
                    modality=None,
                    source=None,
                )
            )

        candidates = self._deduplicate_candidates(all_candidates)
        return sorted(candidates, key=lambda x: x.get("score", 0), reverse=True)

    # ─────────────────────────────────────────────────────────────
    # BM25 retrieval
    # ─────────────────────────────────────────────────────────────

    def _bm25_retrieval(
        self,
        claim: str,
        modalities: list[str],
        candidate_k: int,
    ) -> list[dict]:
        query_tokens = self._tokenize(claim)
        scores = self.bm25.get_scores(query_tokens)

        candidates = []

        for chunk, raw_score in zip(self.bm25_chunks, scores):
            if raw_score <= 0:
                continue

            if modalities and chunk.get("modality") not in modalities:
                continue

            candidate = dict(chunk)
            candidate["bm25_raw_score"] = float(raw_score)
            candidate["retrieval_method"] = "bm25"
            candidates.append(candidate)

        candidates = sorted(
            candidates,
            key=lambda x: x.get("bm25_raw_score", 0),
            reverse=True,
        )[:candidate_k]

        candidates = self._normalize_scores(candidates, "bm25_raw_score", "bm25_score")

        for chunk in candidates:
            chunk["score"] = round(chunk.get("bm25_score", 0.0), 4)

        return candidates

    # ─────────────────────────────────────────────────────────────
    # Hybrid retrieval and reranking
    # ─────────────────────────────────────────────────────────────

    def _hybrid_retrieval(
        self,
        claim: str,
        query_vector: list[float],
        modalities: list[str],
        candidate_k: int,
    ) -> list[dict]:
        dense_candidates = self._dense_retrieval(
            query_vector=query_vector,
            modalities=modalities,
            candidate_k=candidate_k,
        )
        bm25_candidates = self._bm25_retrieval(
            claim=claim,
            modalities=modalities,
            candidate_k=candidate_k,
        )

        dense_candidates = self._normalize_scores(dense_candidates, "dense_score", "dense_norm")
        bm25_candidates = self._normalize_scores(bm25_candidates, "bm25_score", "bm25_norm")

        merged = {}

        def key_for(chunk: dict) -> tuple:
            return (
                chunk.get("url", ""),
                chunk.get("title", ""),
                chunk.get("section", ""),
                chunk.get("text", "")[:160],
            )

        for chunk in dense_candidates:
            key = key_for(chunk)
            merged[key] = dict(chunk)
            merged[key].setdefault("dense_norm", chunk.get("dense_norm", chunk.get("score", 0.0)))
            merged[key].setdefault("bm25_norm", 0.0)

        for chunk in bm25_candidates:
            key = key_for(chunk)
            if key not in merged:
                merged[key] = dict(chunk)
                merged[key].setdefault("dense_norm", 0.0)
            merged[key]["bm25_norm"] = chunk.get("bm25_norm", chunk.get("score", 0.0))
            merged[key]["bm25_raw_score"] = chunk.get("bm25_raw_score", 0.0)

        candidates = list(merged.values())

        for chunk in candidates:
            dense_norm = chunk.get("dense_norm", 0.0)
            bm25_norm = chunk.get("bm25_norm", 0.0)
            chunk["hybrid_score"] = round(0.60 * dense_norm + 0.40 * bm25_norm, 4)
            chunk["score"] = chunk["hybrid_score"]
            chunk["retrieval_method"] = "hybrid"

        return sorted(candidates, key=lambda x: x.get("score", 0), reverse=True)

    def _apply_rerank(self, candidates: list[dict], modalities: list[str]) -> list[dict]:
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

            raw_rerank_score = score + boost
            chunk["rerank_score_raw"] = round(raw_rerank_score, 4)
            reranked.append(chunk)

        if not reranked:
            return sorted(candidates, key=lambda x: x.get("score", 0), reverse=True)

        # Normalize reranking scores to [0, 1].
        # The reranker adds heuristic boosts to the original retrieval score, so
        # raw rerank scores can be greater than 1. Min-max normalization keeps
        # the ranking order while making the displayed scores interpretable.
        raw_scores = [chunk.get("rerank_score_raw", 0.0) for chunk in reranked]
        min_score = min(raw_scores)
        max_score = max(raw_scores)

        for chunk in reranked:
            raw_score = chunk.get("rerank_score_raw", 0.0)

            if max_score > min_score:
                normalized_score = (raw_score - min_score) / (max_score - min_score)
            else:
                normalized_score = 1.0

            chunk["rerank_score"] = round(normalized_score, 4)
            chunk["score"] = chunk["rerank_score"]

        return sorted(reranked, key=lambda x: x.get("rerank_score", x.get("score", 0)), reverse=True)

    def retrieve(self, claim: str) -> tuple[list[dict], list[float]]:
        query_vector = self._encode_claim(claim)
        modalities = self.detect_modalities(claim)

        if self.verbose:
            print(f"[retrieval] strategy: {self.retrieval_strategy}")
            print(f"[retrieval] modalities: {modalities or 'none'}")

        candidate_k = max(self.top_k * 5, 25)

        base_strategy = self.retrieval_strategy.replace("_rerank", "")
        use_rerank = self.retrieval_strategy.endswith("_rerank")

        if base_strategy == "dense":
            candidates = self._dense_retrieval(
                query_vector=query_vector,
                modalities=modalities,
                candidate_k=candidate_k,
            )
        elif base_strategy == "bm25":
            candidates = self._bm25_retrieval(
                claim=claim,
                modalities=modalities,
                candidate_k=candidate_k,
            )
        elif base_strategy == "hybrid":
            candidates = self._hybrid_retrieval(
                claim=claim,
                query_vector=query_vector,
                modalities=modalities,
                candidate_k=candidate_k,
            )
        else:
            raise ValueError(f"Unsupported base strategy: {base_strategy}")

        candidates = self._deduplicate_candidates(candidates)

        if use_rerank:
            candidates = self._apply_rerank(candidates, modalities)
        else:
            candidates = sorted(candidates, key=lambda x: x.get("score", 0), reverse=True)

        selected = candidates[:self.top_k]
        scores = [chunk.get("score", 0.0) for chunk in selected]

        if self.verbose:
            print(f"[retrieval] {len(selected)} chunks retrieved")
            for chunk in selected:
                print(
                    f"  score={chunk.get('score', 0):.3f} | "
                    f"{chunk.get('retrieval_method', '')} | "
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

    def generate_evidence_summary(self, claim: str, chunks: list[dict]) -> str:
        """Generate a short extractive summary of the retrieved evidence."""
        if not chunks:
            return "No evidence was retrieved from the corpus for this claim."

        evidence_lines = []
        for i, chunk in enumerate(chunks, 1):
            title = chunk.get("title", "Unknown title")
            section = chunk.get("section", "")
            source = chunk.get("source", "unknown")
            text = chunk.get("text", "").strip()
            evidence_lines.append(
                f"[{i}] Source: {source} | Title: {title} | Section: {section}\n{text}"
            )

        evidence_block = "\n\n".join(evidence_lines)

        summary_prompt = f"""You are summarizing retrieved corpus evidence for a medical imaging fact-checking system.

Use ONLY the retrieved evidence below.
Do NOT add external medical knowledge.
Do NOT mention facts that are not present in the evidence.
Write a concise summary of the information extracted from the retrieved evidence.
Focus on the evidence relevant to the claim.

CLAIM:
{claim}

RETRIEVED EVIDENCE:
{evidence_block}

OUTPUT:
One short paragraph summarizing what the retrieved evidence says.
"""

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
                {
                    "role": "system",
                    "content": (
                        "You summarize only the retrieved evidence. "
                        "You must not use external knowledge or invent information."
                    ),
                },
                {"role": "user", "content": summary_prompt},
            ],
            options={
                "temperature": LLM_TEMPERATURE,
                "num_predict": 512,
            },
            think=False,
        )

        return response["message"]["content"].strip()

    def verify(self, claim: str) -> FactCheckResult:
        if not claim or not claim.strip():
            raise ValueError("Claim cannot be empty.")

        t_start = time.time()
        original_claim = claim.strip()

        if self.verbose:
            print(f"\nVerifying: {original_claim}")

        # ── Multilingual step 1: translate user claim to English ─────
        if self.multilingual:
            translation_info = translate_claim_to_english(original_claim)
            claim_for_rag = translation_info.translated_text
            original_language = translation_info.source_language
            was_translated = translation_info.was_translated
        else:
            claim_for_rag = original_claim
            original_language = "en"
            was_translated = False

        if self.verbose and was_translated:
            print(f"[translation] detected language: {original_language}")
            print(f"[translation] claim for retrieval: {claim_for_rag}")

        # ── Retrieval + LLM verification always use English ──────────
        chunks, scores = self.retrieve(claim_for_rag)
        raw_response = self.generate(claim_for_rag, chunks)
        parsed = parse_verdict_response(raw_response)

        confidence = compute_confidence_score(
            retrieval_scores=scores,
            verdict=parsed["verdict"],
            top_k=self.top_k,
        )

        summary = self.generate_evidence_summary(claim_for_rag, chunks)

        # ── Multilingual step 2: translate answer fields back ────────
        reasoning = parsed["reasoning"]
        explanation = parsed["explanation"]
        evidence = parsed["evidence"]
        sources = parsed["sources"]

        if self.multilingual and was_translated:
            reasoning = translate_answer_from_english(reasoning, original_language)
            explanation = translate_answer_from_english(explanation, original_language)
            summary = translate_answer_from_english(summary, original_language)
            evidence = translate_list_from_english(evidence, original_language)

            # I would NOT translate sources, because titles/URLs should remain exact.
            sources = parsed["sources"]

        latency = round(time.time() - t_start, 2)

        return FactCheckResult(
            claim=original_claim,
            verdict=parsed["verdict"],
            reasoning=reasoning,
            explanation=explanation,
            summary=summary,
            evidence=evidence,
            sources=sources,
            retrieved=chunks,
            retrieval_scores=scores,
            confidence_score=confidence,
            latency_s=latency,
            raw_response=raw_response,
            original_language=original_language,
            translated_claim=claim_for_rag if was_translated else "",
            was_translated=was_translated,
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
    pipeline = FactCheckPipeline(verbose=True, retrieval_strategy="hybrid_rerank", multilingual=True)

    # test_claims = [
    #     "CT scans use ionizing radiation.",
    #     "MRI scans use ionizing radiation just like CT scans.",
    #     "Ultrasound uses sound waves to create images.",
    #     "X-rays use magnetic fields.",
    #     "PET scans use radioactive tracers.",
    #     "In CT imaging, water is used as a reference with value 0, and air has a value close to -1000.",
    # ]

    test_claims = [
        "CT scans use ionizing radiation.",
        "La resonancia magnética no utiliza radiación ionizante.",
        "La ecografía utiliza ondas sonoras para crear imágenes.",
        "Las radiografías usan campos magnéticos.",
        "PET scans use radioactive tracers.",
    ]

    for claim in test_claims:
        result = pipeline.verify(claim)
        print(result.display())
