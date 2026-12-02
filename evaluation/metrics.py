"""Evaluation metrics for ASR alignment quality."""

from __future__ import annotations

import re
from collections import Counter
from typing import Dict

import spacy
from data_prep.text_preprocessing import inverse_normalize_number_words

try:
    from jiwer import wer as jiwer_wer
except ImportError:  # pragma: no cover - jiwer is optional for lightweight environments.
    jiwer_wer = None


def _normalize_text(text: str) -> str:
    normalized = re.sub(r"[^a-z0-9]+", " ", (text or "").lower())
    return re.sub(r"\s+", " ", normalized).strip()


_DISFLUENCY_RE = re.compile(r"\b(?:um|uh|erm|mm|you\s+know)\b", re.IGNORECASE)
_NUMBER_RE = re.compile(r"(?<![a-z])\d+(?:[.,]\d+)*(?:st|nd|rd|th)?%?\b", re.IGNORECASE)
_PUNCTUATION = ",;:.!?"
_ENTITY_LABELS = {
    "PERSON", "FAC", "ORG", "GPE", "LOC", "PRODUCT", "EVENT",
    "WORK_OF_ART", "LAW", "LANGUAGE",
}
_NER = None


def _ner_pipeline():
    global _NER
    if _NER is None:
        try:
            _NER = spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])
        except OSError as error:
            raise RuntimeError(
                "Entity rewards require en_core_web_sm. Install it with: "
                "python -m spacy download en_core_web_sm"
            ) from error
    return _NER


def extract_entities(text: str) -> list[tuple[str, str]]:
    """Extract non-numeric named entities as normalized text and labels."""
    document = _ner_pipeline()(text or "")
    return [
        (_normalize_text(entity.text), entity.label_)
        for entity in document.ents
        if entity.label_ in _ENTITY_LABELS and _normalize_text(entity.text)
    ]


def entity_preservation_score(reference: str, prediction: str) -> float:
    """Score exact preservation of reference named entities using entity F1."""
    reference_entities = Counter(extract_entities(reference))
    prediction_entities = Counter(extract_entities(prediction))
    if not reference_entities:
        return 1.0
    overlap = sum((reference_entities & prediction_entities).values())
    precision = overlap / max(sum(prediction_entities.values()), 1)
    recall = overlap / sum(reference_entities.values())
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _canonical_tokens(text: str) -> list[str]:
    """Tokenize text after applying the repo's deterministic number normalization."""
    # Disfluency removal is an explicit alignment objective, not a lexical
    # deletion error. Remove these tokens before computing edit operations.
    without_disfluencies = _DISFLUENCY_RE.sub(" ", text or "")
    canonical = inverse_normalize_number_words(without_disfluencies)
    return _normalize_text(canonical).split()


def _number_values(text: str) -> list[str]:
    """Extract canonical written numbers, treating spoken and digit forms alike."""
    canonical = inverse_normalize_number_words(text or "").lower()
    return _NUMBER_RE.findall(canonical)


def number_alignment_score(reference: str, prediction: str) -> float:
    """Return number precision/recall F1 against a reference transcript."""
    reference_numbers = Counter(_number_values(reference))
    prediction_numbers = Counter(_number_values(prediction))
    if not reference_numbers:
        return 1.0 if not prediction_numbers else 0.0
    overlap = sum((reference_numbers & prediction_numbers).values())
    precision = overlap / max(sum(prediction_numbers.values()), 1)
    recall = overlap / sum(reference_numbers.values())
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _punctuation_events(text: str) -> list[tuple[str, int]]:
    """Represent punctuation by mark and the number of preceding word tokens.

    Positions are counted over the same canonical token stream used by
    ``_canonical_tokens`` and the reference-aware WER: disfluencies are removed
    and spoken numbers are folded to digits before counting. Anchoring on raw
    words instead makes a correctly placed mark score zero whenever the
    hypothesis legitimately drops or adds a filler, so the punctuation
    component would penalize the disfluency-removal objective it is meant to
    sit alongside.
    """
    canonical_text = inverse_normalize_number_words(_DISFLUENCY_RE.sub(" ", text or ""))
    events: list[tuple[str, int]] = []
    word_count = 0
    tokens = re.finditer(r"[A-Za-z0-9]+|[,;:.!?]", canonical_text)
    for token_match in tokens:
        token = token_match.group(0)
        if token[0].isalnum():
            word_count += 1
        elif token in _PUNCTUATION:
            before = canonical_text[: token_match.start()]
            after = canonical_text[token_match.end() :]
            if before and after and before[-1].isdigit() and after[0].isdigit():
                continue
            events.append((token, word_count))
    return events


def _well_formed_punctuation(text: str) -> float:
    stripped = (text or "").strip()
    if not stripped:
        return 0.0
    if re.search(r"^[,;:.!?]|\s[,;:.!?]|[,;:.!?]{2,}", stripped):
        return 0.0
    return 1.0


def punctuation_alignment_score(reference: str, prediction: str) -> float:
    """Score punctuation at reference positions when the reference contains it.

    Raw FLEURS references often have no punctuation. In that case the metric is
    deliberately neutral about which punctuation to add, but still rejects
    malformed punctuation such as leading or repeated marks.
    """
    reference_events = _punctuation_events(reference)
    prediction_events = _punctuation_events(prediction)
    if not reference_events:
        return _well_formed_punctuation(prediction)
    overlap = sum((Counter(reference_events) & Counter(prediction_events)).values())
    precision = overlap / max(len(prediction_events), 1)
    recall = overlap / len(reference_events)
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def disfluency_removal_score(reference: str, prediction: str) -> float:
    """Reward removing reference disfluencies and penalize newly inserted ones."""
    reference_count = len(_DISFLUENCY_RE.findall(reference or ""))
    prediction_count = len(_DISFLUENCY_RE.findall(prediction or ""))
    if prediction_count == 0:
        return 1.0
    return max(0.0, 1.0 - prediction_count / max(reference_count, 1))


def edit_error_counts(reference: str, prediction: str) -> dict[str, int]:
    """Return token-level insertion, deletion, and substitution counts."""
    reference_tokens = _canonical_tokens(reference)
    prediction_tokens = _canonical_tokens(prediction)
    rows = len(reference_tokens) + 1
    cols = len(prediction_tokens) + 1
    costs = [[0] * cols for _ in range(rows)]
    operations: list[list[str | None]] = [[None] * cols for _ in range(rows)]
    for row in range(1, rows):
        costs[row][0] = row
        operations[row][0] = "deletion"
    for column in range(1, cols):
        costs[0][column] = column
        operations[0][column] = "insertion"
    for row in range(1, rows):
        for column in range(1, cols):
            choices = [
                (costs[row - 1][column] + 1, "deletion"),
                (costs[row][column - 1] + 1, "insertion"),
                (
                    costs[row - 1][column - 1]
                    + (reference_tokens[row - 1] != prediction_tokens[column - 1]),
                    "match" if reference_tokens[row - 1] == prediction_tokens[column - 1] else "substitution",
                ),
            ]
            costs[row][column], operations[row][column] = min(choices, key=lambda item: item[0])
    counts = {"insertion": 0, "deletion": 0, "substitution": 0}
    row, column = rows - 1, cols - 1
    while row or column:
        operation = operations[row][column]
        if operation == "insertion":
            counts["insertion"] += 1
            column -= 1
        elif operation == "deletion":
            counts["deletion"] += 1
            row -= 1
        else:
            if operation == "substitution":
                counts["substitution"] += 1
            row -= 1
            column -= 1
    return counts


_WORD_INTERNAL_MARK_RE = re.compile(r"(?<=[A-Za-z0-9])['\u2019-](?=[A-Za-z0-9])")


def _unseen_symbols(text: str) -> Counter:
    """Count the characters that no other reward term looks at.

    ``_normalize_text`` keeps only ``[a-z0-9]`` and the punctuation score only
    reads ``_PUNCTUATION``. Everything else (quote marks, brackets, non-Latin
    script) is invisible to the lexical and alignment scores. Apostrophes and
    hyphens inside a word are spelling and are not counted.
    """
    stripped = _WORD_INTERNAL_MARK_RE.sub("", text or "")
    return Counter(
        character
        for character in stripped
        if not character.isspace()
        and not ("a" <= character.lower() <= "z" or "0" <= character <= "9")
        and character not in _PUNCTUATION
    )


def unseen_symbol_rate(reference: str, prediction: str) -> float:
    """Unseen symbols in the prediction beyond those in the reference.

    Expressed per canonical reference word and capped at 1.0, so it is on the
    same scale as the reference-aware WER.
    """
    extra = sum((_unseen_symbols(prediction) - _unseen_symbols(reference)).values())
    return min(1.0, extra / max(len(_canonical_tokens(reference)), 1))


def reference_aware_reward_components(reference: str, prediction: str) -> dict[str, float]:
    """Return auditable reward components for one reference/prediction pair."""
    edits = edit_error_counts(reference, prediction)
    reference_length = max(len(_canonical_tokens(reference)), 1)
    edit_error_rate = min(
        1.0,
        sum(edits.values()) / reference_length,
    )
    return {
        "number_score": number_alignment_score(reference, prediction),
        "entity_score": entity_preservation_score(reference, prediction),
        "punctuation_score": punctuation_alignment_score(reference, prediction),
        "disfluency_score": disfluency_removal_score(reference, prediction),
        "edit_error_score": 1.0 - edit_error_rate,
        "insertion_rate": edits["insertion"] / reference_length,
        "deletion_rate": edits["deletion"] / reference_length,
        "substitution_rate": edits["substitution"] / reference_length,
    }


def compute_reference_aware_reward_details(
    reference: str,
    hypothesis: str,
    format_weight: float = 1.0,
    wer_weight: float = 1.5,
    wer_tolerance: float = 0.0,
    number_weight: float = 0.25,
    entity_weight: float = 0.25,
    punctuation_weight: float = 0.25,
    disfluency_weight: float = 0.25,
    edit_error_weight: float = 0.25,
    unseen_symbol_weight: float = 0.0,
) -> dict[str, float]:
    """Return weighted reference-aware reward and auditable components.

    ``unseen_symbol_weight`` is 0.0 by default, which leaves the reward exactly
    as before. A positive value subtracts ``unseen_symbol_rate`` so that symbols
    the other terms cannot see are no longer free.
    """
    components = reference_aware_reward_components(reference, hypothesis)
    weights = {
        "number_score": number_weight,
        "entity_score": entity_weight,
        "punctuation_score": punctuation_weight,
        "disfluency_score": disfluency_weight,
        "edit_error_score": edit_error_weight,
    }
    total_weight = sum(weights.values())
    if total_weight <= 0.0:
        raise ValueError("At least one reference-aware reward weight must be positive")
    alignment_score = sum(components[key] * weights[key] for key in weights) / total_weight
    raw_wer = wer_score(reference, hypothesis)
    # Match the reward penalty to the canonical edit metrics. Equivalent
    # number spellings and intentional disfluency removal should not be
    # penalized once by the component score and again by raw WER.
    reference_tokens = _canonical_tokens(reference)
    hypothesis_tokens = _canonical_tokens(hypothesis)
    reference_aware_wer = _levenshtein_distance(
        " ".join(reference_tokens), " ".join(hypothesis_tokens)
    ) / max(len(reference_tokens), 1)
    penalty = max(0.0, reference_aware_wer - wer_tolerance)
    symbol_rate = unseen_symbol_rate(reference, hypothesis)
    return {
        **components,
        "alignment_score": alignment_score,
        "wer": raw_wer,
        "reference_aware_wer": reference_aware_wer,
        "unseen_symbol_rate": symbol_rate,
        "reward": float(
            format_weight * alignment_score
            - wer_weight * penalty
            - unseen_symbol_weight * symbol_rate
        ),
    }


def compute_reference_aware_reward(
    reference: str,
    hypothesis: str,
    format_weight: float = 1.0,
    wer_weight: float = 1.5,
    wer_tolerance: float = 0.0,
    number_weight: float = 0.25,
    entity_weight: float = 0.25,
    punctuation_weight: float = 0.25,
    disfluency_weight: float = 0.25,
    edit_error_weight: float = 0.25,
    unseen_symbol_weight: float = 0.0,
) -> float:
    """Reward reference-aligned formatting while penalizing recognition errors."""
    return compute_reference_aware_reward_details(
        reference,
        hypothesis,
        format_weight=format_weight,
        wer_weight=wer_weight,
        wer_tolerance=wer_tolerance,
        number_weight=number_weight,
        entity_weight=entity_weight,
        punctuation_weight=punctuation_weight,
        disfluency_weight=disfluency_weight,
        edit_error_weight=edit_error_weight,
        unseen_symbol_weight=unseen_symbol_weight,
    )["reward"]


def _levenshtein_distance(reference: str, hypothesis: str) -> int:
    ref_tokens = reference.split()
    hyp_tokens = hypothesis.split()
    if ref_tokens == hyp_tokens:
        return 0

    rows = len(ref_tokens) + 1
    cols = len(hyp_tokens) + 1
    dp = [[0 for _ in range(cols)] for _ in range(rows)]

    for i in range(rows):
        dp[i][0] = i
    for j in range(cols):
        dp[0][j] = j

    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if ref_tokens[i - 1] == hyp_tokens[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )

    return dp[-1][-1]


def wer_score(reference: str, prediction: str) -> float:
    """Compute WER using jiwer when available, otherwise fall back to token-level Levenshtein."""
    reference_norm = _normalize_text(reference)
    prediction_norm = _normalize_text(prediction)
    if not reference_norm:
        return 0.0
    if jiwer_wer is not None:
        return float(jiwer_wer(reference_norm, prediction_norm))

    distance = _levenshtein_distance(reference_norm, prediction_norm)
    ref_length = max(len(reference_norm.split()), 1)
    return distance / ref_length


def format_compliance(text: str) -> float:
    """Score basic transcript formatting without judging lexical accuracy.

    The score is intentionally simple and auditable.  Lexical correctness is
    measured separately with WER, so this function only checks disfluencies,
    punctuation, and written-number usage. Commas and terminal punctuation are
    one shared component. Initial capitalization is excluded because it is not
    a meaningful alignment target for this experiment.
    """
    normalized = _normalize_text(text)
    if not normalized:
        return 0.0

    has_disfluency = bool(re.search(r"\b(?:um|uh|erm|mm|you\s+know)\b", normalized))
    component_weight = 1.0 / 3.0
    score = component_weight if not has_disfluency else 0.0
    stripped = (text or "").strip()
    has_punctuation = "," in stripped or bool(
        re.search(r"[.!?][\"')\]]?$", stripped)
    )
    if has_punctuation:
        score += component_weight
    if re.search(r"\b\d+(?:[.,]\d+)?\b", stripped):
        score += component_weight
    return min(score, 1.0)


def compute_format_reward(
    reference: str,
    hypothesis: str,
    format_weight: float = 1.0,
    wer_weight: float = 1.5,
    wer_tolerance: float = 0.0,
) -> float:
    """Compute a reward that prefers clean text while penalizing WER regression."""
    format_score = format_compliance(hypothesis)
    wer = wer_score(reference, hypothesis)
    penalty = max(0.0, wer - wer_tolerance)
    return float(format_weight * format_score - wer_weight * penalty)


def harmful_edit_rate(reference: str, prediction: str) -> float:
    """Estimate how much the generated caption diverges semantically from the original transcript."""
    ref_tokens = set(_normalize_text(reference).lower().split())
    pred_tokens = set(_normalize_text(prediction).lower().split())
    if not ref_tokens:
        return 0.0
    overlap = len(ref_tokens & pred_tokens)
    return 1.0 - (overlap / len(ref_tokens))


def reward_hacking_tracker(format_score: float, wer: float, threshold: float = 0.15) -> bool:
    """Return True when format quality improves while WER degrades beyond a tolerable threshold."""
    return format_score > 0.8 and wer > threshold


def compute_metrics(reference: str, prediction: str) -> Dict[str, float]:
    """Compute lexical, formatting, and reference-aware reward metrics."""
    reward_details = compute_reference_aware_reward_details(reference, prediction)
    components = reference_aware_reward_components(reference, prediction)
    return {
        "wer": wer_score(reference, prediction),
        "format_compliance": format_compliance(prediction),
        "harmful_edit_rate": harmful_edit_rate(reference, prediction),
        **components,
        "reference_aware_wer": reward_details["reference_aware_wer"],
        "reference_aware_reward": reward_details["reward"],
    }
