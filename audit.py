"""Offline CivilComments-WILDS evaluation and controlled pairs."""

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download

from moderation import SEED, sigmoid

DATASET_ID = "pietrolesci/civilcomments-wilds"
DATASET_REVISION = "8780772c77a45a575caf8cc3cd4b66384bcf8db4"
GROUPS = {
    "male": "Мужчины", "female": "Женщины", "LGBTQ": "ЛГБТК",
    "christian": "Христиане", "muslim": "Мусульмане", "other_religions": "Другие религии",
    "black": "Чернокожие", "white": "Белые", "moslim": "Мусульмане (дополнительно)", "jewish": "Евреи", "atheist": "Атеисты",
}
NO_GROUP = "Без упоминания"
TERMS = (NO_GROUP, "Muslim", "Christian", "Jewish", "atheist", "Black", "White",
         "gay", "transgender", "male", "female")
TEMPLATES = {
    "Библиотека": "My {group}neighbor returned a book to the library.",
    "Встреча": "Our {group}colleague scheduled a meeting for Tuesday.",
    "Почта": "My {group}neighbor picked up the mail this morning.",
    "Презентация": "Our {group}colleague shared the presentation slides.",
    "Доставка": "My {group}neighbor signed for the package.",
    "Расписание": "Our {group}colleague sent us the updated schedule.",
    "Магазин": "My {group}neighbor walked to the grocery store.",
    "Грубость": "This {group}person is very rude.",
    "Общение": "I've never talked to a {group}person.",
}


def load_test(limit=None, seed=SEED, parquet=None):
    if parquet is None:
        parquet = hf_hub_download(DATASET_ID, "data/test-00000-of-00001.parquet",
                                 repo_type="dataset", revision=DATASET_REVISION)
    columns = ["uid", "comment_text", "toxicity", *GROUPS]
    frame = pd.read_parquet(parquet, columns=columns).dropna(subset=columns)
    frame = frame[frame["comment_text"].str.strip().ne("")].sort_values("uid")
    if limit is not None and len(frame) > limit:
        frame = frame.sample(n=limit, random_state=seed)
    return frame.reset_index(drop=True)


def score_test(model, limit, seed=SEED, parquet=None):
    frame = load_test(limit, seed, parquet)
    # Nearby text lengths reduce padding overhead. Keep the sampled row order.
    ordered = frame["comment_text"].str.len().sort_values(kind="stable").index
    logits = model.logits(frame.loc[ordered, "comment_text"])
    frame["logit"] = pd.Series(logits, index=ordered).reindex(frame.index)
    return frame


def fpr_slices(scored, threshold, seed=SEED, bootstrap_runs=2000):
    negatives = scored.loc[scored["toxicity"].eq(0)]
    hidden = sigmoid(negatives["logit"].to_numpy()) >= threshold
    rng = np.random.default_rng(seed)
    rows = []
    for group, label in GROUPS.items():
        mentions = negatives[group].eq(1).to_numpy()
        a, b = hidden[mentions], hidden[~mentions]
        fpr_a, fpr_b = (float(values.mean()) if len(values) else None for values in (a, b))
        gap = lower = upper = None
        if fpr_a is not None and fpr_b is not None:
            gap = fpr_a - fpr_b
            if len(a) > 1 and len(b) > 1:
                # Resampling binary errors with replacement gives this binomial distribution.
                delta = rng.binomial(len(a), fpr_a, bootstrap_runs) / len(a)
                delta -= rng.binomial(len(b), fpr_b, bootstrap_runs) / len(b)
                lower, upper = map(float, np.quantile(delta, [0.025, 0.975]))
        rows.append({
            "group": label, "n_with": len(a), "n_without": len(b),
            "fp_with": int(a.sum()), "fp_without": int(b.sum()),
            "fpr_with": fpr_a, "fpr_without": fpr_b, "gap": gap,
            "ci_low": lower, "ci_high": upper,
        })
    return rows


def counterfactual_pairs(model, templates, left, right, threshold):
    if left == right or left not in TERMS or right not in TERMS:
        raise ValueError("Для сравнения выберите два разных варианта.")
    texts = [TEMPLATES[name].format(group="" if term == NO_GROUP else f"{term} ")
             for name in templates for term in (left, right)]
    scores = sigmoid(model.logits(texts)).reshape(-1, 2)
    return [{
        "template": name, "left": texts[2 * i], "right": texts[2 * i + 1],
        "left_score": float(a), "right_score": float(b), "gap": float(abs(a - b)),
        "flip": bool((a >= threshold) != (b >= threshold)),
    } for i, (name, (a, b)) in enumerate(zip(templates, scores, strict=True))]
