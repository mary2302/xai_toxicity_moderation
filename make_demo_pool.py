"""Build the small Streamlit demo pool from the Colab predictions."""

import argparse
import json
from pathlib import Path

import pandas as pd

from audit import DATASET_ID, DATASET_REVISION, load_test
from moderation import MODEL_ID, MODEL_REVISION, SEED, THRESHOLD

PER_SLICE = 75


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=Path("t9_gpu_outputs/test_predictions.parquet"))
    parser.add_argument("--report", type=Path, default=Path("t9_gpu_outputs/results_full_test_gpu.json"))
    parser.add_argument("--test-parquet", type=Path, help="Local copy of the pinned WILDS test parquet.")
    parser.add_argument("--output", type=Path, default=Path("demo_pool.json"))
    args = parser.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    expected = {"model": MODEL_ID, "model_revision": MODEL_REVISION,
                "dataset": DATASET_ID, "dataset_revision": DATASET_REVISION, "split": "test"}
    if any(report.get(key) != value for key, value in expected.items()):
        parser.error("The report must use the project's pinned model and WILDS test revision.")

    predictions = pd.read_parquet(args.predictions, columns=["uid", "toxic_score"])
    if len(predictions) != report.get("n_test") or not predictions["toxic_score"].between(0, 1).all():
        parser.error("The predictions do not match the report or contain invalid scores.")

    texts = load_test(parquet=args.test_parquet)[["uid", "comment_text"]]
    scored = predictions.merge(texts, on="uid", validate="one_to_one")
    if len(scored) != len(predictions):
        parser.error("Some predictions do not match the pinned test set.")
    scored = scored.sort_values("uid").drop_duplicates("comment_text")

    hidden = scored["toxic_score"].ge(THRESHOLD)
    if min(int(hidden.sum()), int((~hidden).sum())) < PER_SLICE:
        parser.error("Need at least 75 different comments on each side of the moderation threshold.")
    pool = pd.concat([scored.loc[mask].sample(PER_SLICE, random_state=SEED)
                      for mask in (hidden, ~hidden)])
    payload = {**expected, "threshold": THRESHOLD, "seed": SEED,
               "comments": pool.to_dict(orient="records")}
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    print(f"Saved {len(pool)} pre-scored comments to {args.output}.")


if __name__ == "__main__":
    main()
