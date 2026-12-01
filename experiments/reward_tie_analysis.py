"""Audit reward-tie routing and compare aligned validation predictions."""

import json
import random
import re
from collections import Counter
from decimal import Decimal
from statistics import mean

from data_prep.text_preprocessing import inverse_normalize_number_words
from evaluation.metrics import wer_score


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def paired_rows(left, right):
    if not left or len(left) != len(right):
        raise ValueError("Predictions must cover the same nonempty sample set")
    for first, second in zip(left, right, strict=True):
        if (first["id"], first["reference"]) != (second["id"], second["reference"]):
            raise ValueError("Prediction IDs, references, or their order differ")
        yield first, second


def audit(runs, run_ids):
    fallback = read_rows(runs / run_ids["fallback"] / "samples.jsonl")
    routed = [row for row in fallback if row["sft_weight"] > 0]
    counts = Counter()
    examples = []
    for row in routed:
        reason = row["route_reason"]
        if reason == "reward_tie":
            canonical = {
                tuple(re.findall(r"[a-z0-9]+", inverse_normalize_number_words(h).lower()))
                for h in row["hypotheses"]
            }
            reason = "equivalent_after_normalization" if len(canonical) == 1 else "different_normalized_text"
        counts[reason] += 1
        examples.append({key: row[key] for key in ("reference", "hypotheses", "rewards", "route_reason")})
        examples[-1]["audit_category"] = reason
    sft, mixed = (read_rows(runs / run_ids[mode] / "final_predictions.jsonl") for mode in ("sft", "mixed"))
    changes = [
        {"id": a["id"], "reference": a["reference"], "sft": a["prediction"], "mixed": b["prediction"]}
        for a, b in paired_rows(sft, mixed) if a["prediction"] != b["prediction"]
    ]
    return {"samples": len(fallback), "fallback_count": len(routed), "routing": counts,
            "fallback_examples": examples, "sft_mixed_pairs": len(sft), "sft_mixed_changes": changes}


def number_spans(text):
    # This metric targets cardinal digit spans and decimal values.
    return re.findall(r"(?<!\w)[+-]?\d+(?:,\d{3})*(?:\.\d+)?(?!\w)", text)


def number_values(text):
    # Keep punctuation as a boundary between number words. In particular, a
    # comma after a word must not hide that word or join it to the next number.
    text = re.sub(r"(?<=[A-Za-z])([,;:!?…]+|\.(?![A-Za-z]))", r" \1 ", text)
    text = re.sub(r"""(?<!\w)(["“‘(\[])|(?<=[A-Za-z])(["”’\])])(?=\s|$|[.,;:!?])""",
                  r" \g<0> ", text)
    # A leading 1–3 digit group followed by three-digit groups is a conventional
    # thousands spelling. Keep ordinary adjacent numbers such as "2 6" intact.
    text = re.sub(r"(?<![\w.,])\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?!\w)",
                  lambda match: match[0].replace(" ", "").replace("\u00a0", "").replace("\u202f", ""), text)
    normalized = inverse_normalize_number_words(text)
    return [Decimal(span.replace(",", "")) for span in number_spans(normalized)]


def score_predictions(rows):
    scores = {"wer": [], "number_normalized_wer": [], "format_compliance": [],
              "number_value_exact": [], "number_written_form_exact": []}
    for row in rows:
        reference, prediction = row["reference"], row["prediction"]
        scores["wer"].append(row["wer"])
        scores["format_compliance"].append(row["format_compliance"])
        scores["number_normalized_wer"].append(wer_score(
            inverse_normalize_number_words(reference), inverse_normalize_number_words(prediction)
        ))
        values = number_values(reference)
        if values:
            scores["number_value_exact"].append(float(values == number_values(prediction)))
        spans = number_spans(reference)
        if spans:
            scores["number_written_form_exact"].append(float(spans == number_spans(prediction)))
    return scores


def paired_interval(candidate, control, draws=2000):
    delta = [a - b for a, b in zip(candidate, control, strict=True)]
    if not delta:
        return None
    rng = random.Random(13)
    size = len(delta)
    estimates = sorted(sum(rng.choices(delta, k=size)) / size for _ in range(draws))
    return {"delta": mean(delta), "ci95": [estimates[int(draws * 0.025)], estimates[int(draws * 0.975) - 1]],
            "examples": size}


def compare(predictions):
    scores = {}
    for mode, rows in predictions.items():
        for _ in paired_rows(predictions["base"], rows):
            pass
        scores[mode] = score_predictions(rows)
    return {
        "metrics": {mode: {metric: {"mean": mean(values) if values else None, "examples": len(values)}
                           for metric, values in model.items()} for mode, model in scores.items()},
        "paired_fallback_deltas": {
            mode: {metric: paired_interval(values, scores[mode][metric])
                   for metric, values in scores["fallback"].items()}
            for mode in ("grpo", "sft")
        },
    }
