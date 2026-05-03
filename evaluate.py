"""
evaluate.py — Automated evaluation of the multimodal RAG fact-checking pipeline.
"""

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from evaluation_dataset import (
    EVALUATION_CLAIMS,
    get_by_difficulty,
    print_summary,
)

try:
    from evaluation_dataset import MULTILINGUAL_EVALUATION_CLAIMS
except ImportError:
    MULTILINGUAL_EVALUATION_CLAIMS = []
from rag_pipeline import FactCheckPipeline


VALID_VERDICTS = ["TRUE", "FALSE", "NOT ENOUGH INFORMATION"]


def compute_metrics(results: list[dict]) -> dict:
    total = len(results)
    correct = 0
    parse_errors = 0

    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    confusion = defaultdict(Counter)

    hits = 0
    total_chunks = 0
    total_score = 0.0
    total_latency = 0.0
    total_confidence = 0.0
    confidence_by_verdict = defaultdict(list)
    retrieved_modalities = Counter()

    for row in results:
        expected = row["expected"]
        predicted = row["predicted"]

        if predicted == "PARSE_ERROR":
            parse_errors += 1
            confusion[expected]["PARSE_ERROR"] += 1
            fn[expected] += 1
        else:
            confusion[expected][predicted] += 1

            if predicted == expected:
                correct += 1
                tp[expected] += 1
            else:
                fp[predicted] += 1
                fn[expected] += 1

        if row.get("retrieved_count", 0) > 0:
            hits += 1

        total_chunks += row.get("retrieved_count", 0)
        total_score += row.get("top_score", 0.0)
        total_latency += row.get("latency_s", 0.0)

        confidence = row.get("confidence_score", 0.0)
        total_confidence += confidence
        if predicted in VALID_VERDICTS:
            confidence_by_verdict[predicted].append(confidence)

        for modality in row.get("retrieved_modalities", []):
            retrieved_modalities[modality] += 1

    accuracy = correct / total if total else 0.0

    class_metrics = {}
    f1_scores = []

    for cls in VALID_VERDICTS:
        precision = tp[cls] / (tp[cls] + fp[cls]) if (tp[cls] + fp[cls]) else 0.0
        recall = tp[cls] / (tp[cls] + fn[cls]) if (tp[cls] + fn[cls]) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

        class_metrics[cls] = {
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
            "tp": tp[cls],
            "fp": fp[cls],
            "fn": fn[cls],
        }
        f1_scores.append(f1)

    n_valid = total - parse_errors

    return {
        "total": total,
        "correct": correct,
        "parse_errors": parse_errors,
        "accuracy": round(accuracy, 3),
        "macro_f1": round(sum(f1_scores) / len(f1_scores), 3),
        "per_class": class_metrics,
        "confusion": {k: dict(v) for k, v in confusion.items()},
        "rag": {
            "hit_rate": round(hits / total, 3) if total else 0.0,
            "avg_chunks_retrieved": round(total_chunks / n_valid, 2) if n_valid else 0.0,
            "avg_top_score": round(total_score / n_valid, 3) if n_valid else 0.0,
            "no_evidence_rate": round(1 - hits / total, 3) if total else 0.0,
            "avg_latency_s": round(total_latency / n_valid, 2) if n_valid else 0.0,
            "avg_confidence_score": round(total_confidence / n_valid, 3) if n_valid else 0.0,
            "avg_confidence_by_predicted_verdict": {
                verdict: round(sum(values) / len(values), 3)
                for verdict, values in confidence_by_verdict.items()
                if values
            },
            "retrieved_modalities": dict(retrieved_modalities),
        },
    }


def print_metrics(metrics: dict) -> None:
    print(f"\n{'=' * 70}")
    print("  EVALUATION RESULTS")
    print(f"{'=' * 70}")

    print(f"  Total claims evaluated:  {metrics['total']}")
    print(f"  Correct:                 {metrics['correct']}")
    print(f"  Parse errors:            {metrics['parse_errors']}")

    print("\n  ── Prompting Metrics ──────────────────────────────────")
    print(f"  Overall Accuracy:        {metrics['accuracy']:.1%}")
    print(f"  Macro F1:                {metrics['macro_f1']:.3f}")

    print()
    print(f"  {'Class':<30} {'P':>6} {'R':>6} {'F1':>6}")
    print(f"  {'-' * 52}")

    for cls, values in metrics["per_class"].items():
        print(
            f"  {cls:<30} "
            f"{values['precision']:>6.3f} "
            f"{values['recall']:>6.3f} "
            f"{values['f1']:>6.3f}"
        )

    print("\n  ── RAG Metrics ─────────────────────────────────────────")
    rag = metrics["rag"]
    print(f"  Hit Rate@K:              {rag['hit_rate']:.1%}")
    print(f"  Avg chunks retrieved:    {rag['avg_chunks_retrieved']}")
    print(f"  Avg top similarity:      {rag['avg_top_score']:.3f}")
    print(f"  Avg latency per claim:   {rag['avg_latency_s']:.1f}s")
    print(f"  Avg confidence score:    {rag['avg_confidence_score']:.3f}")

    if rag.get("avg_confidence_by_predicted_verdict"):
        print("\n  Avg confidence by predicted verdict:")
        for verdict, value in sorted(rag["avg_confidence_by_predicted_verdict"].items()):
            print(f"    {verdict:<30} {value:>6.3f}")

    print("\n  Retrieved modalities:")
    for modality, count in sorted(rag.get("retrieved_modalities", {}).items()):
        print(f"    {modality:<15} {count:>4}")

    print(f"{'=' * 70}\n")


def run_evaluation(
    claims: list[dict],
    output_path: Path | None = None,
    experiment_name: str = "dense",
    retrieval_strategy: str = "dense",
    multilingual: bool = False,
    verbose: bool = True,
) -> dict:

    pipeline = FactCheckPipeline(
        verbose=False,
        retrieval_strategy=retrieval_strategy,
        multilingual=multilingual,
    )

    all_results = []

    print(f"\nExperiment: {experiment_name}")
    print(f"Retrieval strategy: {retrieval_strategy}")
    print(f"Multilingual mode: {multilingual}")
    print(f"Evaluating {len(claims)} claims...\n")

    for i, item in enumerate(claims, 1):
        claim = item["claim"]
        expected = item["expected_verdict"]

        print(f"[{i:>2}/{len(claims)}] {claim[:80]}")

        try:
            result = pipeline.verify(claim)

            predicted = result.verdict
            retrieved_count = len(result.retrieved)
            top_score = result.retrieval_scores[0] if result.retrieval_scores else 0.0
            latency = result.latency_s
            confidence_score = getattr(result, "confidence_score", 0.0)
            retrieved_modalities = [
                chunk.get("modality", "unknown")
                for chunk in result.retrieved
                if chunk.get("modality")
            ]
            original_language = getattr(result, "original_language", "en")
            translated_claim = getattr(result, "translated_claim", "")
            was_translated = getattr(result, "was_translated", False)

        except Exception as exc:
            print(f"  ERROR: {exc}")
            predicted = "PARSE_ERROR"
            retrieved_count = 0
            top_score = 0.0
            latency = 0.0
            confidence_score = 0.0
            retrieved_modalities = []
            original_language = item.get("language", "unknown")
            translated_claim = ""
            was_translated = False

        match = "✅" if predicted == expected else "❌"
        print(
            f"  {match} Expected: {expected:<30} "
            f"Got: {predicted:<30} "
            f"Top score: {top_score:.3f} "
            f"Confidence: {confidence_score:.3f} "
            f"Chunks: {retrieved_count} "
            f"Latency: {latency:.2f}s"
        )

        if was_translated:
            print(f"      Language: {original_language} | translated query: {translated_claim[:80]}")

        all_results.append({
            "claim": claim,
            "expected": expected,
            "predicted": predicted,
            "retrieved_count": retrieved_count,
            "top_score": top_score,
            "confidence_score": confidence_score,
            "latency_s": latency,
            "retrieved_modalities": retrieved_modalities,
            "original_language": original_language,
            "translated_claim": translated_claim,
            "was_translated": was_translated,
            "difficulty": item.get("difficulty", ""),
            "category": item.get("category", ""),
            "modality": item.get("modality", ""),
        })

    metrics = compute_metrics(all_results)

    if verbose:
        print_metrics(metrics)

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

    return metrics


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--strategy", type=str, default="dense")
    parser.add_argument("--experiment", type=str, default="dense")
    parser.add_argument("--output", type=str, default="output/eval.json")
    parser.add_argument("--difficulty", type=str, default=None, choices=["easy", "medium", "hard"])
    parser.add_argument(
        "--multilingual",
        action="store_true",
        help="Enable multilingual mode for the normal evaluation dataset.",
    )
    parser.add_argument(
        "--multilingual-test",
        action="store_true",
        help="Evaluate Spanish claims using MULTILINGUAL_EVALUATION_CLAIMS.",
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="Print evaluation dataset summary and exit.",
    )

    args = parser.parse_args()

    if args.summary:
        print_summary()
        return

    if args.multilingual_test:
        if not MULTILINGUAL_EVALUATION_CLAIMS:
            raise ValueError(
                "MULTILINGUAL_EVALUATION_CLAIMS was not found in evaluation_dataset.py. "
                "Add the multilingual claims before running --multilingual-test."
            )

        claims = MULTILINGUAL_EVALUATION_CLAIMS
        multilingual = True
        experiment_name = f"{args.experiment}_multilingual"

        if args.output == "output/eval.json":
            output_path = Path(f"output/eval_multilingual_{args.strategy}.json")
        else:
            output_path = Path(args.output)

    else:
        if args.difficulty:
            claims = get_by_difficulty(args.difficulty)
        else:
            claims = EVALUATION_CLAIMS

        multilingual = args.multilingual
        experiment_name = args.experiment
        output_path = Path(args.output)

    run_evaluation(
        claims=claims,
        output_path=output_path,
        experiment_name=experiment_name,
        retrieval_strategy=args.strategy,
        multilingual=multilingual,
    )


if __name__ == "__main__":
    main()