"""Toxicity scoring, Integrated Gradients and explanation checks."""

import math
import random
import re
from dataclasses import dataclass
from itertools import combinations
from threading import Lock

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ID = "unitary/toxic-bert"
MODEL_REVISION = "4d6c22e74ba2fdd26bc4f7238f50766b045a0d94"
THRESHOLD = 0.50
MAX_LENGTH = 256
SEED = 42
WORD_PATTERN = re.compile(r"\w+(?:['’\-]\w+)*")


def sigmoid(logits):
    return np.exp(-np.logaddexp(0.0, -np.asarray(logits)))


def select_device(requested):
    available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available(), "cpu": True}
    if requested == "auto":
        return next(name for name, enabled in available.items() if enabled)
    if not available.get(requested, False):
        raise ValueError(f"Устройство {requested} недоступно. Выберите auto или cpu.")
    return requested


@dataclass
class Word:
    text: str
    start: int
    end: int
    tokens: tuple[int, ...]
    attribution: float


@dataclass
class Explanation:
    text: str
    encoded: dict[str, torch.Tensor]
    words: list[Word]
    logit: float
    baseline_logit: float
    completeness_error: float
    truncated: bool

    @property
    def top(self):
        return sorted(
            (i for i, word in enumerate(self.words) if word.attribution > 0),
            key=lambda i: -self.words[i].attribution,
        )[:3]


def word_attributions(text, offsets, contributions):
    words = []
    # Token offsets refer to the original text. Group subwords before ranking.
    cursor = 0
    for match in WORD_PATTERN.finditer(text):
        while cursor < len(offsets) and offsets[cursor][1] <= match.start():
            cursor += 1
        end = cursor
        while end < len(offsets) and offsets[end][0] < match.end():
            end += 1
        tokens = tuple(i for i in range(cursor, end) if offsets[i][1] > offsets[i][0])
        if tokens:
            shown_end = max(offsets[i][1] for i in tokens)
            words.append(Word(text[match.start():shown_end], match.start(), shown_end, tokens,
                              float(sum(contributions[i] for i in tokens))))
        cursor = end
    return words


class ToxicModel:
    def __init__(self, device="auto"):
        self.device = select_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION, use_fast=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, use_safetensors=True, attn_implementation="eager"
        ).to(self.device).eval()
        self.model.requires_grad_(False)
        self.target = self.model.config.label2id["toxic"]
        self.lock = Lock()

    def logits(self, texts, batch_size=16):
        texts = list(texts)
        chunks = []
        with self.lock, torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                inputs = self.tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                                        max_length=MAX_LENGTH, return_tensors="pt").to(self.device)
                chunks.append(self.model(**inputs).logits[:, self.target].cpu().numpy())
        return np.concatenate(chunks) if chunks else np.empty(0)

    def explain(self, text, baseline="mask", steps=32, step_batch=4):
        if baseline not in {"mask", "zero"} or steps < 1 or step_batch < 1:
            raise ValueError("Нужен baseline mask или zero и положительное число шагов.")
        encoded = self.tokenizer(text, truncation=True, max_length=MAX_LENGTH, return_tensors="pt",
                                 return_offsets_mapping=True, return_special_tokens_mask=True)
        special = encoded.pop("special_tokens_mask").bool()
        offsets = encoded.pop("offset_mapping")[0].tolist()
        inputs = {name: value.to(self.device) for name, value in encoded.items()}
        ids = inputs.pop("input_ids")
        content = (~special).to(self.device)

        with self.lock, torch.enable_grad():
            with torch.no_grad():
                embed = self.model.get_input_embeddings()
                original = embed(ids)
                if baseline == "mask":
                    reference = embed(ids.masked_fill(content, self.tokenizer.mask_token_id))
                else:
                    reference = original.masked_fill(content.unsqueeze(-1), 0.0)
                difference = original - reference
                logit = self.model(inputs_embeds=original, **inputs).logits[0, self.target].item()
                reference_logit = self.model(inputs_embeds=reference, **inputs).logits[0, self.target].item()

            gradient_sum = torch.zeros_like(original)
            for start in range(0, steps, step_batch):
                alphas = (torch.arange(start, min(start + step_batch, steps), device=self.device,
                                       dtype=original.dtype) + 0.5) / steps
                path = (reference + alphas[:, None, None] * difference).requires_grad_()
                repeated = {name: value.expand(len(alphas), -1) for name, value in inputs.items()}
                output = self.model(inputs_embeds=path, **repeated).logits[:, self.target]
                gradient = torch.autograd.grad(output.sum(), path)[0]
                gradient_sum += gradient.sum(dim=0, keepdim=True)

            contributions = (difference * gradient_sum / steps).sum(dim=-1)[0].cpu().numpy()

        error = abs(float(contributions.sum()) - (logit - reference_logit))
        last_offset = max((end for _, end in offsets), default=0)
        truncated = len(self.tokenizer.tokenize(text, verbose=False)) + 2 > MAX_LENGTH
        return Explanation(text, dict(encoded), word_attributions(text, offsets, contributions),
                           logit, reference_logit, error, truncated and last_offset < len(text.rstrip()))

    def masked_logits(self, explanation, word_sets, batch_size=16):
        """Mask every subtoken in a selected word on the same encoded input."""
        output = []
        with self.lock, torch.inference_mode():
            for start in range(0, len(word_sets), batch_size):
                batch = word_sets[start:start + batch_size]
                inputs = {name: value.repeat(len(batch), 1) for name, value in explanation.encoded.items()}
                for row, indices in enumerate(batch):
                    for index in indices:
                        inputs["input_ids"][row, list(explanation.words[index].tokens)] = self.tokenizer.mask_token_id
                inputs = {name: value.to(self.device) for name, value in inputs.items()}
                output.extend(self.model(**inputs).logits[:, self.target].cpu().tolist())
        return np.asarray(output)


def sample_word_sets(n_words, size, limit, rng):
    if not 0 < size <= n_words:
        return []
    total = math.comb(n_words, size)
    if total <= limit:
        return list(combinations(range(n_words), size))
    samples = {}
    while len(samples) < limit:
        samples[tuple(sorted(rng.sample(range(n_words), size)))] = None
    return list(samples)


@dataclass
class Faithfulness:
    correlation: float | None
    n_sets: int
    comprehensiveness: float | None
    random_drop: float | None
    random_count: int
    masked_score: float | None


def check_explanation(model, explanation, seed=SEED):
    rng = random.Random(seed)
    n_words = len(explanation.words)
    sampled = sample_word_sets(n_words, 3, 50, rng)
    top = tuple(sorted(explanation.top))
    # Reuse the faithfulness samples when k = 3. For k < 3 use one matched draw.
    controls = sampled if len(top) == 3 else sample_word_sets(n_words, len(top), 2, rng)
    controls = [indices for indices in controls if indices != top]
    if len(top) < 3:
        controls = controls[:1]
    variants = list(dict.fromkeys(sampled + ([top] if top else []) + controls))
    affected = dict(zip(variants, model.masked_logits(explanation, variants), strict=True))
    drops = [explanation.logit - affected[indices] for indices in sampled]
    sums = [sum(explanation.words[i].attribution for i in indices) for indices in sampled]
    correlation = None
    if len(sampled) >= 3 and np.std(sums) > 1e-8 and np.std(drops) > 1e-8:
        correlation = float(np.corrcoef(sums, drops)[0, 1])
    comp = float(explanation.logit - affected[top]) if top else None
    random_drop = float(explanation.logit - np.mean([affected[indices] for indices in controls])) if controls else None
    masked_score = float(sigmoid(affected[top])) if top else None
    return Faithfulness(correlation, len(sampled), comp, random_drop, len(controls), masked_score)


def baseline_check(model, explanation):
    other = model.explain(explanation.text, baseline="zero")
    before, after = set(explanation.top), set(other.top)
    return {
        "mask_top": [explanation.words[i].text for i in explanation.top],
        "zero_top": [other.words[i].text for i in other.top],
        "same_top": before == after,
        "overlap": len(before & after),
        "sign_changes": sum(a.attribution * b.attribution < 0
                            for a, b in zip(explanation.words, other.words, strict=True)),
    }


def punctuation_check(model, explanation, threshold=THRESHOLD, tolerance=0.02):
    """Compare with a punctuation-only edit and align words by occurrence."""
    text = explanation.text.rstrip()
    edited = text[:-1] if text.endswith(".") else text + "."
    # A period inside the truncated-away suffix says nothing about stability.
    if not edited or explanation.truncated:
        return None
    other = model.explain(edited)
    a, b = float(sigmoid(explanation.logit)), float(sigmoid(other.logit))
    same_words = [w.text for w in explanation.words] == [w.text for w in other.words]
    comparable = same_words and (a >= threshold) == (b >= threshold) and abs(a - b) <= tolerance
    before, after = set(explanation.top), set(other.top)
    return {
        "score_gap": abs(a - b),
        "comparable": comparable,
        "same_top": before == after if comparable else None,
        "overlap": len(before & after) if comparable else None,
        "edited_top": [other.words[i].text for i in other.top],
    }
