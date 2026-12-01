"""Factor the existing reward into independent content and digit ablations."""
from data_prep.text_preprocessing import inverse_normalize_number_words
from evaluation.metrics import format_compliance, wer_score
from experiments.reward_tie_analysis import number_spans, number_values


def reward_components(reference, hypothesis, variant, display_reference=None):
    """Return content WER and format score with the original score scale."""
    if variant not in ("A", "B", "C", "D"):
        raise ValueError(f"Unknown reward variant {variant!r}")
    if variant in ("B", "D"):
        content = wer_score(
            inverse_normalize_number_words(reference),
            inverse_normalize_number_words(hypothesis),
        )
    else:
        content = wer_score(reference, hypothesis)
    style = format_compliance(hypothesis)
    if variant in ("C", "D"):
        if not display_reference:
            raise ValueError("Reference-aware digit reward requires raw_transcription")
        hypothesis_digits = bool(number_spans(hypothesis))
        # Subtract exactly the legacy digit-presence feature, including for
        # formats outside the stricter numeric evaluator's span grammar.
        import re
        if re.search(r"\b\d+(?:[.,]\d+)?\b", hypothesis.strip()):
            style -= 1 / 3
        reference_digits = number_spans(display_reference)
        if (
            reference_digits and hypothesis_digits
            and reference_digits == number_spans(hypothesis)
            and number_values(display_reference) == number_values(hypothesis)
        ):
            style += 1 / 3
    return content, style
