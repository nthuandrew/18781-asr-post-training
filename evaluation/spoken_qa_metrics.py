"""Normalization and answer metrics for spoken question answering."""

from __future__ import annotations

from collections import Counter
import re
import string
from typing import Sequence


def normalize_answer(text: str) -> str:
    text = str(text).lower()
    text = "".join(character for character in text if character not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def answer_exact_match(prediction: str, answer: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(answer))


def answer_token_f1(prediction: str, answer: str) -> float:
    predicted = normalize_answer(prediction).split()
    expected = normalize_answer(answer).split()
    if not predicted or not expected:
        return float(predicted == expected)
    overlap = sum((Counter(predicted) & Counter(expected)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(predicted)
    recall = overlap / len(expected)
    return 2.0 * precision * recall / (precision + recall)


def spoken_qa_metrics(
    prediction: str, answers: Sequence[str]
) -> dict[str, float]:
    if not answers:
        raise ValueError("Spoken QA metrics require at least one reference answer")
    exact = max(answer_exact_match(prediction, answer) for answer in answers)
    token_f1 = max(answer_token_f1(prediction, answer) for answer in answers)
    predicted_tokens = normalize_answer(prediction).split()
    shortest_answer = min(
        max(len(normalize_answer(answer).split()), 1) for answer in answers
    )
    excess = max(len(predicted_tokens) - shortest_answer, 0) / shortest_answer
    return {
        "answer_exact_match": exact,
        "answer_f1": token_f1,
        "unsupported_answer_rate": 1.0 - token_f1,
        "answer_length_tokens": float(len(predicted_tokens)),
        "excess_answer_length": float(excess),
    }
