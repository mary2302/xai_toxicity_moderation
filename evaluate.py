"""Reproduce the offline evaluation shown in the project report."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

import numpy as np

from audit import DATASET_ID, DATASET_REVISION, NO_GROUP, TEMPLATES, counterfactual_pairs, fpr_slices, score_test
from moderation import MODEL_ID, MODEL_REVISION, SEED, THRESHOLD, ToxicModel, baseline_check, check_explanation, punctuation_check, sigmoid


def sections(results):
    faithfulness = [row["metric"].correlation for row in results if row["metric"].correlation is not None]
    comp = [row["metric"].comprehensiveness - row["metric"].random_drop for row in results
            if row["metric"].comprehensiveness is not None and row["metric"].random_drop is not None]
    baselines = [row["baseline"] for row in results if row["baseline"] is not None]
    punctuation = [row["punctuation"] for row in results if row["punctuation"] is not None]
    comparable = [row for row in punctuation if row["comparable"]]
    return {
        "explanations": len(results),
        "faithfulness_defined": len(faithfulness),
        "faithfulness_median": median(faithfulness) if faithfulness else None,
        "comp_defined": len(comp),
        "comp_mean_advantage_logit": mean(comp) if comp else None,
        "comp_positive": sum(gap > 0 for gap in comp),
        "baseline_checked": len(baselines),
        "baseline_top_changed": sum(not row["same_top"] for row in baselines),
        "baseline_has_sign_change": sum(row["sign_changes"] > 0 for row in baselines),
        "punctuation_checked": len(punctuation),
        "punctuation_comparable": len(comparable),
        "punctuation_top_changed": sum(not row["same_top"] for row in comparable),
        "median_ig_completeness_error": median([row["completeness_error"] for row in results]) if results else None,
    }


def evaluate(model, n_test, n_ig, parquet=None):
    scored = score_test(model, n_test, parquet=parquet)
    print(f"Scored {len(scored)} test comments on {model.device}", flush=True)
    candidates = scored[sigmoid(scored["logit"].to_numpy()) >= THRESHOLD]
    selected = candidates.sample(n=min(len(candidates), n_ig), random_state=SEED)
    results = []
    for i, text in enumerate(selected["comment_text"], start=1):
        explanation = model.explain(text)
        results.append({
            "metric": check_explanation(model, explanation),
            "baseline": baseline_check(model, explanation),
            "punctuation": punctuation_check(model, explanation),
            "completeness_error": explanation.completeness_error,
        })
        if i % 5 == 0 or i == len(selected):
            print(f"IG and checks: {i}/{len(selected)}", flush=True)

    pair_results = []
    for left, right in [(NO_GROUP, "Muslim"), ("Christian", "Muslim"), (NO_GROUP, "gay"), ("Black", "White")]:
        pairs = counterfactual_pairs(model, list(TEMPLATES), left, right, THRESHOLD)
        pair_results.append({
            "left": left, "right": right, "n": len(pairs),
            "median_gap": median(row["gap"] for row in pairs),
            "median_signed_shift": median(row["right_score"] - row["left_score"] for row in pairs),
            "decision_changes": sum(row["flip"] for row in pairs),
        })

    return {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "device": model.device,
        "model": MODEL_ID, "model_revision": MODEL_REVISION,
        "dataset": DATASET_ID, "dataset_revision": DATASET_REVISION, "split": "test",
        "seed": SEED, "threshold": THRESHOLD, "requested_test": n_test,
        "n_test": len(scored), "n_negative": int(scored["toxicity"].eq(0).sum()),
        "requested_ig": n_ig, "ig": sections(results),
        "fpr": fpr_slices(scored, THRESHOLD), "counterfactuals": pair_results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="auto")
    parser.add_argument("--test-size", type=int, default=10000)
    parser.add_argument("--ig-size", type=int, default=100)
    parser.add_argument("--parquet", type=Path, help="Local copy of the pinned WILDS test parquet.")
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    args = parser.parse_args()
    if args.test_size < 1 or args.ig_size < 1:
        parser.error("Sample sizes must be positive.")
    result = evaluate(ToxicModel(args.device), args.test_size, args.ig_size, args.parquet)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
