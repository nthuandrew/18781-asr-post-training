"""Score lexical and display targets separately and evaluate uniform N-best MBR."""

import re
from collections import Counter
from statistics import mean

from data_prep.text_preprocessing import inverse_normalize_number_words
from evaluation.metrics import wer_score
from experiments.reward_tie_analysis import number_spans, number_values, paired_interval


def punctuation_events(text):
    """Count punctuation anchored to its preceding word, excluding numeric separators."""
    text = re.sub(r"(?<=\d)[.,](?=\d)", "", text)
    return Counter((word.lower(), punctuation) for word, punctuation in
                   re.findall(r"(\w+)\s*([,.!?;:])", text))


def aligned_scores(rows, references):
    """Use the lexical reference for WER and the display reference for formatting."""
    observations = {"wer": [], "number_normalized_wer": [], "number_value_exact": [],
                    "digit_joint_exact": []}
    punctuation = Counter()
    digit_correct = 0
    for row, (sample_id, lexical, display) in zip(rows, references, strict=True):
        if (row["id"], row["reference"]) != (sample_id, lexical) or not display:
            raise ValueError("Prediction and FLEURS display-reference rows are not aligned")
        prediction = row["prediction"]
        observations["wer"].append(wer_score(lexical, prediction))
        observations["number_normalized_wer"].append(wer_score(
            inverse_normalize_number_words(lexical), inverse_normalize_number_words(prediction)
        ))
        reference_values = number_values(display)
        correct_value = bool(reference_values) and reference_values == number_values(prediction)
        if reference_values:
            observations["number_value_exact"].append(float(correct_value))
        reference_digits = number_spans(display)
        if reference_digits and reference_values:
            digit_correct += correct_value
            observations["digit_joint_exact"].append(
                float(correct_value and reference_digits == number_spans(prediction))
            )
        gold, predicted = punctuation_events(display), punctuation_events(prediction)
        punctuation.update({"matches": sum((gold & predicted).values()),
                            "reference": sum(gold.values()), "predicted": sum(predicted.values())})
    matched = sum(observations["digit_joint_exact"])
    totals = punctuation["reference"] + punctuation["predicted"]
    metrics = {name: {"mean": mean(values) if values else None, "examples": len(values)}
               for name, values in observations.items()}
    metrics["digit_style_given_correct_value"] = {
        "mean": matched / digit_correct if digit_correct else None, "examples": digit_correct
    }
    metrics["punctuation"] = {**punctuation, "f1": 2 * punctuation["matches"] / totals if totals else None}
    return metrics, observations


def select_mbr(hypotheses):
    """Minimize expected WER over an equally weighted N-best list, breaking ties by rank."""
    if not hypotheses:
        return ""
    return min(hypotheses, key=lambda candidate: mean(
        wer_score(pseudo_reference, candidate) for pseudo_reference in hypotheses
    ))


def compare_mbr(rows):
    """Score top-1, MBR and oracle on identical candidate pools."""
    top1, mbr, oracle = [], [], []
    changes = []
    for row in rows:
        hypotheses = row["hypotheses"] or [""]
        reference = row["reference"]
        selected = select_mbr(hypotheses)
        top1.append(wer_score(reference, hypotheses[0]))
        mbr.append(wer_score(reference, selected))
        oracle.append(min(wer_score(reference, candidate) for candidate in hypotheses))
        if selected != hypotheses[0]:
            changes.append({"id": row["id"], "reference": reference,
                            "top1": hypotheses[0], "mbr": selected,
                            "delta": mbr[-1] - top1[-1]})
    return {"examples": len(rows), "top1_wer": mean(top1), "mbr_wer": mean(mbr),
            "oracle_wer": mean(oracle), "paired_mbr_minus_top1": paired_interval(mbr, top1),
            "changes": changes}
