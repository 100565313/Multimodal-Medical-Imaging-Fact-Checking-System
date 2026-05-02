"""
evaluate.py — Automated evaluation of the multimodal RAG fact-checking pipeline.

This version is designed for fair comparison between retrieval strategies.

Important limitation:
The evaluation dataset does not contain manually annotated relevant chunk IDs.
Therefore, true retrieval metrics such as Recall@K, Precision@K, MRR and nDCG@K
are not computed here. Instead, we report retrieval-related proxy metrics:
- average number of retrieved chunks
- average top similarity score
- retrieved modalities
- retrieved sources
- response latency

A confidence score is also computed from the retrieved evidence.
"""

import argparse
import csv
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


def compute_confidence_score(result) -> float:
    """
    Confidence score based on retrieved evidence.

    It combines:
    - top similarity score
    - average similarity score
    - number of retrieved chunks

    It does NOT use hidden LLM probabilities.
    """

    scores = result.retrieval_scores

    if not scores:
        return 0.0

    top_score = max(scores)
    avg_score = sum(scores) / len(scores)
    evidence_factor = min(len(scores) / 5, 1.0)

    confidence = (
        0.50 * top_score +
        0.35 * avg_score +
        0.15 * evidence_factor
    )

    return round(max(0.0, min(confidence, 1.0)), 3)


def compute_metrics(results: list[dict]) -> dict:
    total = len(results)
    correct = 0
    parse_errors = 0

    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)
    confusion = defaultdict(Counter)

    total_chunks = 0
    total_score = 0.0
    total_latency = 0.0
    total_confidence = 0.0

    retrieved_modalities = Counter()
    retrieved_sources = Counter()

    predicted_nei = 0
    wrong_nei = 0
    false_supported = 0

    for row in results:
        expected = row["expected"]
        predicted = row["predicted"]

        if predicted == "NOT ENOUGH INFORMATION":
            predicted_nei += 1

        if expected in ["TRUE", "FALSE"] and predicted == "NOT ENOUGH INFORMATION":
            wrong_nei += 1

        if expected == "NOT ENOUGH INFORMATION" and predicted in ["TRUE", "FALSE"]:
            false_supported += 1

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

        total_chunks += row.get("retrieved_count", 0)
        total_score += row.get("top_score", 0.0)
        total_latency += row.get("latency_s", 0.0)
        total_confidence += row.get("confidence_score", 0.0)

        for modality in row.get("retrieved_modalities", []):
            retrieved_modalities[modality] += 1

        for source in row.get("retrieved_sources", []):
            retrieved_sources[source] += 1

    accuracy = correct / total if total else 0.0

    class_metrics = {}
    f1_scores = []

    for cls in VALID_VERDICTS:
        precision = tp[cls] / (tp[cls] + fp[cls]) if (tp[cls] + fp[cls]) else 0.0
        recall = tp[cls] / (tp[cls] + fn[cls]) if (tp[cls] + fn[cls]) else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )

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
    total_retrieved_sources = sum(retrieved_sources.values())

    pubmed_chunks = retrieved_sources.get("pubmed", 0)
    medlineplus_chunks = retrieved_sources.get("medlineplus", 0)

    return {
        "total": total,
        "correct": correct,
        "parse_errors": parse_errors,
        "accuracy": round(accuracy, 3),
        "macro_f1": round(sum(f1_scores) / len(f1_scores), 3),
        "per_class": class_metrics,
        "confusion": {k: dict(v) for k, v in confusion.items()},
        "retrieval": {
            "avg_chunks_retrieved": round(total_chunks / n_valid, 2) if n_valid else 0.0,
            "avg_top_score": round(total_score / n_valid, 3) if n_valid else 0.0,
            "retrieved_modalities": dict(retrieved_modalities),
            "retrieved_sources": dict(retrieved_sources),
            "pubmed_chunk_rate": round(pubmed_chunks / total_retrieved_sources, 3)
            if total_retrieved_sources else 0.0,
            "medlineplus_chunk_rate": round(medlineplus_chunks / total_retrieved_sources, 3)
            if total_retrieved_sources else 0.0,
        },
        "behavior": {
            "predicted_nei_rate": round(predicted_nei / total, 3) if total else 0.0,
            "wrong_nei_rate": round(wrong_nei / total, 3) if total else 0.0,
            "false_supported_rate": round(false_supported / total, 3) if total else 0.0,
            "avg_confidence_score": round(total_confidence / total, 3) if total else 0.0,
        },
        "efficiency": {
            "avg_latency_s": round(total_latency / n_valid, 2) if n_valid else 0.0,
        },
        "limitations": {
            "true_recall_precision_mrr_ndcg": (
                "Not computed because the dataset does not include manually "
                "annotated relevant chunk IDs."
            )
        },
    }


def print_metrics(metrics: dict) -> None:
    print(f"\n{'=' * 80}")
    print("  EVALUATION RESULTS")
    print(f"{'=' * 80}")

    print(f"  Total claims evaluated:  {metrics['total']}")
    print(f"  Correct:                 {metrics['correct']}")
    print(f"  Parse errors:            {metrics['parse_errors']}")

    print("\n  ── End-to-End Metrics ─────────────────────────────────────")
    print(f"  Accuracy:                {metrics['accuracy']:.1%}")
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

    print("\n  ── Confusion Matrix ────────────────────────────────────────")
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

    print("\n  ── Retrieval Proxy Metrics ────────────────────────────────")
    retrieval = metrics["retrieval"]
    print(f"  Avg chunks retrieved:    {retrieval['avg_chunks_retrieved']}")
    print(f"  Avg top similarity:      {retrieval['avg_top_score']:.3f}")
    print(f"  PubMed chunk rate:       {retrieval['pubmed_chunk_rate']:.1%}")
    print(f"  MedlinePlus chunk rate:  {retrieval['medlineplus_chunk_rate']:.1%}")

    print("\n  Retrieved modalities:")
    for modality, count in sorted(retrieval.get("retrieved_modalities", {}).items()):
        print(f"    {modality:<15} {count:>4}")

    print("\n  Retrieved sources:")
    for source, count in sorted(retrieval.get("retrieved_sources", {}).items()):
        print(f"    {source:<15} {count:>4}")

    print("\n  ── Behavior Metrics ───────────────────────────────────────")
    behavior = metrics["behavior"]
    print(f"  Predicted NEI rate:      {behavior['predicted_nei_rate']:.1%}")
    print(f"  Wrong NEI rate:          {behavior['wrong_nei_rate']:.1%}")
    print(f"  False supported rate:    {behavior['false_supported_rate']:.1%}")
    print(f"  Avg confidence score:    {behavior['avg_confidence_score']:.3f}")

    print("\n  ── Efficiency ─────────────────────────────────────────────")
    print(f"  Avg latency per claim:   {metrics['efficiency']['avg_latency_s']:.2f}s")

    print("\n  Note:")
    print("  True Recall@K, Precision@K, MRR and nDCG@K are not computed")
    print("  because no manually annotated relevant chunk IDs are available.")

    print(f"{'=' * 80}\n")


def print_group_breakdown(results: list[dict], field: str, title: str) -> None:
    grouped = defaultdict(list)

    for row in results:
        grouped[row.get(field, "unknown")].append(row)

    print(f"\n  ── Accuracy by {title} ──────────────────────────────")

    for group, rows in sorted(grouped.items()):
        correct = sum(1 for row in rows if row["predicted"] == row["expected"])
        acc = correct / len(rows) if rows else 0.0
        print(f"  {group:<25} {correct:>2}/{len(rows):<2} ({acc:.1%})")


def append_comparison_row(
    metrics: dict,
    experiment_name: str,
    retrieval_strategy: str,
    output_csv: Path,
) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    row = {
        "experiment": experiment_name,
        "retrieval_strategy": retrieval_strategy,
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],

        "true_precision": metrics["per_class"]["TRUE"]["precision"],
        "true_recall": metrics["per_class"]["TRUE"]["recall"],
        "true_f1": metrics["per_class"]["TRUE"]["f1"],

        "false_precision": metrics["per_class"]["FALSE"]["precision"],
        "false_recall": metrics["per_class"]["FALSE"]["recall"],
        "false_f1": metrics["per_class"]["FALSE"]["f1"],

        "nei_precision": metrics["per_class"]["NOT ENOUGH INFORMATION"]["precision"],
        "nei_recall": metrics["per_class"]["NOT ENOUGH INFORMATION"]["recall"],
        "nei_f1": metrics["per_class"]["NOT ENOUGH INFORMATION"]["f1"],

        "avg_chunks_retrieved": metrics["retrieval"]["avg_chunks_retrieved"],
        "avg_top_score": metrics["retrieval"]["avg_top_score"],
        "pubmed_chunk_rate": metrics["retrieval"]["pubmed_chunk_rate"],
        "medlineplus_chunk_rate": metrics["retrieval"]["medlineplus_chunk_rate"],

        "predicted_nei_rate": metrics["behavior"]["predicted_nei_rate"],
        "wrong_nei_rate": metrics["behavior"]["wrong_nei_rate"],
        "false_supported_rate": metrics["behavior"]["false_supported_rate"],
        "avg_confidence_score": metrics["behavior"]["avg_confidence_score"],

        "avg_latency_s": metrics["efficiency"]["avg_latency_s"],
    }

    file_exists = output_csv.exists()

    with open(output_csv, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)

    print(f"\nComparison row appended to: {output_csv}")


def run_evaluation(
    claims: list[dict],
    output_path: Path | None = None,
    comparison_csv: Path | None = None,
    experiment_name: str = "baseline",
    retrieval_strategy: str = "dense_balanced",
    verbose: bool = True,
) -> dict:
    pipeline = FactCheckPipeline(verbose=False)

    raw_results = []
    all_results = []

    print(f"\nEvaluating {len(claims)} claims...\n")

    for i, item in enumerate(claims, 1):
        claim = item["claim"]
        expected = item["expected_verdict"]

        print(f"[{i:>2}/{len(claims)}] {claim[:90]}")

        try:
            result = pipeline.verify(claim)

            predicted = result.verdict
            retrieved_count = len(result.retrieved)
            scores = result.retrieval_scores
            top_score = scores[0] if scores else 0.0
            latency = result.latency_s
            raw_response = result.raw_response
            confidence_score = compute_confidence_score(result)

            retrieved_modalities = [
                chunk.get("modality", "unknown")
                for chunk in result.retrieved
            ]

            retrieved_sources = [
                chunk.get("source", "unknown")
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
            scores = []
            top_score = 0.0
            latency = 0.0
            raw_response = str(exc)
            confidence_score = 0.0
            retrieved_modalities = []
            retrieved_sources = []
            retrieved_titles = []

        match = "✅" if predicted == expected else "❌"

        print(
            f"  {match} Expected: {expected:<30} "
            f"Got: {predicted:<30} "
            f"Confidence: {confidence_score:.3f}"
        )

        row = {
            "claim": claim,
            "expected": expected,
            "predicted": predicted,
            "correct": predicted == expected,

            "difficulty": item["difficulty"],
            "category": item["category"],
            "modality": item.get("modality", "unknown"),
            "notes": item["notes"],

            "retrieved_count": retrieved_count,
            "top_score": top_score,
            "latency_s": latency,
            "confidence_score": confidence_score,

            "retrieval_scores": scores,
            "retrieved_modalities": retrieved_modalities,
            "retrieved_sources": retrieved_sources,
            "retrieved_titles": retrieved_titles,
        }

        all_results.append(row)
        raw_results.append({**row, "raw_response": raw_response})

    metrics = compute_metrics(all_results)

    if verbose:
        print_metrics(metrics)
        print_group_breakdown(all_results, "difficulty", "difficulty")
        print_group_breakdown(all_results, "modality", "modality")
        print_group_breakdown(all_results, "category", "category")

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "experiment_name": experiment_name,
        "retrieval_strategy": retrieval_strategy,
        "n_claims": len(claims),
        "metrics": metrics,
        "results": raw_results,
    }

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        print(f"\nResults saved to: {output_path}")

    if comparison_csv:
        append_comparison_row(
            metrics=metrics,
            experiment_name=experiment_name,
            retrieval_strategy=retrieval_strategy,
            output_csv=comparison_csv,
        )

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate the medical imaging RAG fact-checking pipeline"
    )

    parser.add_argument(
        "--difficulty",
        choices=["easy", "medium", "hard", "all"],
        default="all",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="output/eval_results.json",
    )

    parser.add_argument(
        "--comparison-csv",
        type=str,
        default="output/comparison_metrics.csv",
    )

    parser.add_argument(
        "--experiment",
        type=str,
        default="baseline",
    )

    parser.add_argument(
        "--strategy",
        type=str,
        default="dense_balanced",
    )

    parser.add_argument(
        "--summary",
        action="store_true",
        help="Only print dataset summary without running evaluation",
    )

    args = parser.parse_args()

    if args.summary:
        print_summary()
        return

    if args.difficulty == "all":
        claims = EVALUATION_CLAIMS
    else:
        claims = get_by_difficulty(args.difficulty)

    run_evaluation(
        claims=claims,
        output_path=Path(args.output),
        comparison_csv=Path(args.comparison_csv),
        experiment_name=args.experiment,
        retrieval_strategy=args.strategy,
        verbose=True,
    )


if __name__ == "__main__":
    main()