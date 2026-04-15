"""
evaluate.py — Automated evaluation of the RAG fact-checking pipeline.

Runs all 40 claims from evaluation_dataset.py through the pipeline,
computes RAG and prompting metrics, and saves a full results report.

Usage:
    python evaluate.py                  # full evaluation (40 claims)
    python evaluate.py --subset easy    # only easy claims
    python evaluate.py --n 10           # first 10 claims only (quick test)
    python evaluate.py --output results/eval_run1.json

Metrics computed:
  Prompting (verdict quality):
    - Accuracy overall
    - Accuracy per class (TRUE / FALSE / NEI)
    - F1 per class (macro F1)
    - Confusion matrix

  RAG (retrieval quality):
    - Hit Rate@K  : % of claims with at least 1 chunk retrieved above min_score
    - Avg chunks retrieved per claim
    - Avg top similarity score
    - No-evidence rate : % of claims where retrieval returned nothing
    - Avg latency per claim (seconds)
"""

import json
import time
import argparse
from pathlib import Path
from collections import defaultdict, Counter

from evaluation_dataset import EVALUATION_CLAIMS, get_by_difficulty, print_summary
from rag_pipeline import FactCheckPipeline


# ── Label mapping ─────────────────────────────────────────────────────
VALID_VERDICTS = {"TRUE", "FALSE", "NOT ENOUGH INFORMATION"}


# ── Metrics ───────────────────────────────────────────────────────────

def compute_metrics(results: list[dict]) -> dict:
    """
    Compute all evaluation metrics from a list of result dicts.
    Each dict has: claim, expected, predicted, retrieved_count, top_score, latency_s
    """
    total   = len(results)
    correct = 0
    parse_errors = 0

    # Per-class counters: TP, FP, FN
    classes  = ["TRUE", "FALSE", "NOT ENOUGH INFORMATION"]
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)

    # Confusion matrix: confusion[expected][predicted] = count
    confusion = defaultdict(Counter)

    # RAG metrics
    hits         = 0   # at least 1 chunk retrieved
    total_chunks = 0
    total_score  = 0.0
    total_latency= 0.0

    for r in results:
        expected  = r["expected"]
        predicted = r["predicted"]

        # Handle parse errors
        if predicted == "PARSE_ERROR":
            parse_errors += 1
            confusion[expected]["PARSE_ERROR"] += 1
            fn[expected] += 1
            continue

        confusion[expected][predicted] += 1

        if predicted == expected:
            correct += 1
            tp[expected] += 1
        else:
            fp[predicted] += 1
            fn[expected]  += 1

        # RAG
        if r["retrieved_count"] > 0:
            hits += 1
        total_chunks += r["retrieved_count"]
        total_score  += r.get("top_score", 0.0)
        total_latency+= r.get("latency_s", 0.0)

    # Accuracy
    accuracy = correct / total if total else 0.0

    # Per-class precision, recall, F1
    class_metrics = {}
    f1_scores = []
    for cls in classes:
        precision = tp[cls] / (tp[cls] + fp[cls]) if (tp[cls] + fp[cls]) > 0 else 0.0
        recall    = tp[cls] / (tp[cls] + fn[cls]) if (tp[cls] + fn[cls]) > 0 else 0.0
        f1        = (2 * precision * recall / (precision + recall)
                     if (precision + recall) > 0 else 0.0)
        class_metrics[cls] = {
            "precision": round(precision, 3),
            "recall":    round(recall,    3),
            "f1":        round(f1,        3),
            "tp": tp[cls], "fp": fp[cls], "fn": fn[cls],
        }
        f1_scores.append(f1)

    macro_f1 = sum(f1_scores) / len(f1_scores) if f1_scores else 0.0

    # RAG metrics
    n_valid = total - parse_errors
    rag_metrics = {
        "hit_rate":            round(hits / total, 3) if total else 0.0,
        "avg_chunks_retrieved": round(total_chunks / n_valid, 2) if n_valid else 0.0,
        "avg_top_score":       round(total_score  / n_valid, 3) if n_valid else 0.0,
        "no_evidence_rate":    round(1 - hits / total, 3) if total else 0.0,
        "avg_latency_s":       round(total_latency / n_valid, 2) if n_valid else 0.0,
    }

    return {
        "total":        total,
        "correct":      correct,
        "parse_errors": parse_errors,
        "accuracy":     round(accuracy, 3),
        "macro_f1":     round(macro_f1, 3),
        "per_class":    class_metrics,
        "confusion":    {k: dict(v) for k, v in confusion.items()},
        "rag":          rag_metrics,
    }


# ── Pretty printer ────────────────────────────────────────────────────

def print_metrics(metrics: dict):
    print(f"\n{'='*62}")
    print(f"  EVALUATION RESULTS")
    print(f"{'='*62}")
    print(f"  Total claims evaluated:  {metrics['total']}")
    print(f"  Correct:                 {metrics['correct']}")
    print(f"  Parse errors:            {metrics['parse_errors']}")
    print(f"\n  ── Prompting Metrics ──────────────────────────────────")
    print(f"  Overall Accuracy:        {metrics['accuracy']:.1%}")
    print(f"  Macro F1:                {metrics['macro_f1']:.3f}")
    print()
    print(f"  {'Class':<28} {'P':>6} {'R':>6} {'F1':>6}")
    print(f"  {'-'*50}")
    for cls, m in metrics["per_class"].items():
        label = cls[:27]
        print(f"  {label:<28} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>6.3f}")

    print(f"\n  ── Confusion Matrix ────────────────────────────────────")
    labels = ["TRUE", "FALSE", "NOT ENOUGH INFORMATION"]
    header = f"  {'Actual \\ Predicted':<26}"
    for pred in labels:
        header += f" {pred[:6]:>8}"
    print(header)
    for exp in labels:
        row = f"  {exp[:25]:<26}"
        for pred in labels:
            count = metrics["confusion"].get(exp, {}).get(pred, 0)
            row += f" {count:>8}"
        print(row)

    print(f"\n  ── RAG Metrics ─────────────────────────────────────────")
    rag = metrics["rag"]
    print(f"  Hit Rate@K:              {rag['hit_rate']:.1%}")
    print(f"  No-evidence Rate:        {rag['no_evidence_rate']:.1%}")
    print(f"  Avg chunks retrieved:    {rag['avg_chunks_retrieved']}")
    print(f"  Avg top similarity:      {rag['avg_top_score']:.3f}")
    print(f"  Avg latency per claim:   {rag['avg_latency_s']:.1f}s")
    print(f"{'='*62}\n")


# ── Per-difficulty breakdown ──────────────────────────────────────────

def print_difficulty_breakdown(results: list[dict]):
    by_diff = defaultdict(list)
    for r in results:
        by_diff[r["difficulty"]].append(r)

    print(f"\n  ── Accuracy by Difficulty ──────────────────────────────")
    for diff in ["easy", "medium", "hard"]:
        items = by_diff[diff]
        if not items:
            continue
        correct = sum(1 for r in items if r["predicted"] == r["expected"])
        print(f"  {diff:<10} {correct}/{len(items)}  ({correct/len(items):.1%})")


# ── Main evaluation loop ──────────────────────────────────────────────

def run_evaluation(
    claims:      list[dict],
    output_path: Path = None,
    verbose:     bool = True,
) -> dict:

    pipeline = FactCheckPipeline(verbose=False)

    raw_results = []
    all_results = []

    print(f"\nEvaluating {len(claims)} claims...\n")

    for i, item in enumerate(claims, 1):
        claim    = item["claim"]
        expected = item["expected_verdict"]

        print(f"[{i:>2}/{len(claims)}] {claim[:65]}")

        try:
            result = pipeline.verify(claim)
            predicted      = result.verdict
            retrieved_count = len(result.retrieved)
            top_score      = result.retrieval_scores[0] if result.retrieval_scores else 0.0
            latency        = result.latency_s
            raw_response   = result.raw_response
        except Exception as e:
            print(f"  ERROR: {e}")
            predicted      = "PARSE_ERROR"
            retrieved_count = 0
            top_score      = 0.0
            latency        = 0.0
            raw_response   = str(e)

        match = "✅" if predicted == expected else "❌"
        print(f"  {match}  Expected: {expected:<30}  Got: {predicted}")

        row = {
            "claim":            claim,
            "expected":         expected,
            "predicted":        predicted,
            "correct":          predicted == expected,
            "difficulty":       item["difficulty"],
            "category":         item["category"],
            "retrieved_count":  retrieved_count,
            "top_score":        top_score,
            "latency_s":        latency,
            "notes":            item["notes"],
        }
        all_results.append(row)

        raw_results.append({**row, "raw_response": raw_response})

    # Compute metrics
    metrics = compute_metrics(all_results)

    if verbose:
        print_metrics(metrics)
        print_difficulty_breakdown(all_results)

    # Save results
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "timestamp":  time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_claims":   len(claims),
            "metrics":    metrics,
            "results":    raw_results,
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"\nFull results saved to: {output_path}")

    return metrics


# ── Entry point ───────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate RAG fact-checker")
    parser.add_argument("--subset",  choices=["easy","medium","hard"], default=None)
    parser.add_argument("--n",       type=int, default=None,
                        help="Run only the first N claims (quick test)")
    parser.add_argument("--output",  type=str, default="output/eval_results.json")
    args = parser.parse_args()

    print_summary()

    # Select claims
    if args.subset:
        claims = get_by_difficulty(args.subset)
        print(f"Running subset: {args.subset} ({len(claims)} claims)")
    else:
        claims = EVALUATION_CLAIMS

    if args.n:
        claims = claims[:args.n]
        print(f"Limited to first {args.n} claims")

    run_evaluation(
        claims=claims,
        output_path=Path(args.output),
        verbose=True,
    )


if __name__ == "__main__":
    main()
