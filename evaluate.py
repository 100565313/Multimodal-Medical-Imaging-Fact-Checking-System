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

    print("\n  ── Confusion Matrix ────────────────────────────────────")
    labels = VALID_VERDICTS
    header = f"  {'Actual / Predicted':<28}"
    for pred in labels:
        header += f" {pred[:8]:>10}"
    print(header)

    for expected in labels:
        row = f"  {expected[:27]:<28}"
        for pred in labels:
            row += f" {metrics['confusion'].get(expected, {}).get(pred, 0):>10}"
        print(row)

    print("\n  ── RAG Metrics ─────────────────────────────────────────")
    rag = metrics["rag"]
    print(f"  Hit Rate@K:              {rag['hit_rate']:.1%}")
    print(f"  No-evidence Rate:        {rag['no_evidence_rate']:.1%}")
    print(f"  Avg chunks retrieved:    {rag['avg_chunks_retrieved']}")
    print(f"  Avg top similarity:      {rag['avg_top_score']:.3f}")
    print(f"  Avg latency per claim:   {rag['avg_latency_s']:.1f}s")

    print("\n  Retrieved modalities:")
    for modality, count in sorted(rag.get("retrieved_modalities", {}).items()):
        print(f"    {modality:<15} {count:>4}")

    print(f"{'=' * 70}\n")


def print_group_breakdown(results: list[dict], field: str, title: str) -> None:
    grouped = defaultdict(list)

    for row in results:
        grouped[row.get(field, "unknown")].append(row)

    print(f"\n  ── Accuracy by {title} ──────────────────────────────")

    for group, rows in sorted(grouped.items()):
        correct = sum(1 for row in rows if row["predicted"] == row["expected"])
        acc = correct / len(rows) if rows else 0.0
        print(f"  {group:<20} {correct:>2}/{len(rows):<2} ({acc:.1%})")


def run_evaluation(
    claims: list[dict],
    output_path: Path | None = None,
    verbose: bool = True,
) -> dict:
    pipeline = FactCheckPipeline(verbose=False)

    raw_results = []
    all_results = []

    print(f"\nEvaluating {len(claims)} claims...\n")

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
            raw_response = result.raw_response
            retrieved_modalities = [
                chunk.get("modality", "unknown")
                for chunk in result.retrieved
            ]
            retrieved_titles = [
                chunk.get("title", "")
                for chunk in result.retrieved
            ]

        except Exception as exc:
            print(f"  ERROR: {exc}")
            predicted = "PARSE_ERROR"
            retrieved_count = 0
            top_score = 0.0
            latency = 0.0
            raw_response = str(exc)
            retrieved_modalities = []
            retrieved_titles = []

        match = "✅" if predicted == expected else "❌"
        print(f"  {match} Expected: {expected:<30} Got: {predicted}")

        row = {
            "claim": claim,
            "expected": expected,
            "predicted": predicted,
            "correct": predicted == expected,
            "difficulty": item["difficulty"],
            "category": item["category"],
            "modality": item.get("modality", "unknown"),
            "retrieved_count": retrieved_count,
            "top_score": top_score,
            "latency_s": latency,
            "retrieved_modalities": retrieved_modalities,
            "retrieved_titles": retrieved_titles,
            "notes": item["notes"],
        }

        all_results.append(row)
        raw_results.append({**row, "raw_response": raw_response})

    metrics = compute_metrics(all_results)

    if verbose:
        print_metrics(metrics)
        print_group_breakdown(all_results, "difficulty", "difficulty")
        print_group_breakdown(all_results, "modality", "modality")
        print_group_breakdown(all_results, "category", "category")

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)

        report = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_claims": len(claims),
            "metrics": metrics,
            "results": raw_results,
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        print(f"\nFull results saved to: {output_path}")

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate multimodal RAG fact-checker")

    parser.add_argument("--subset", choices=["easy", "medium", "hard"], default=None)
    parser.add_argument(
        "--modality",
        choices=["ct", "mri", "ultrasound", "xray", "nuclear", "multi"],
        default=None,
    )
    parser.add_argument("--n", type=int, default=None)
    parser.add_argument("--output", type=str, default="output/eval_results.json")

    args = parser.parse_args()

    print_summary()

    claims = EVALUATION_CLAIMS

    if args.subset:
        claims = get_by_difficulty(args.subset)

    if args.modality:
        claims = [claim for claim in claims if claim.get("modality") == args.modality]

    if args.n:
        claims = claims[:args.n]

    run_evaluation(
        claims=claims,
        output_path=Path(args.output),
        verbose=True,
    )


if __name__ == "__main__":
    main()