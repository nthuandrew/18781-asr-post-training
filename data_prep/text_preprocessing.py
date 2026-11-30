"""Deterministic training-target transforms for ASR formatting experiments."""

from __future__ import annotations

import re
from typing import Callable


_SMALL = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_TENS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_SCALES = {"hundred": 100, "thousand": 1_000, "million": 1_000_000}
_ORDINALS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
    "thirteenth": 13,
    "fourteenth": 14,
    "fifteenth": 15,
    "sixteenth": 16,
    "seventeenth": 17,
    "eighteenth": 18,
    "nineteenth": 19,
    "twentieth": 20,
    "thirtieth": 30,
    "fortieth": 40,
    "fiftieth": 50,
    "sixtieth": 60,
    "seventieth": 70,
    "eightieth": 80,
    "ninetieth": 90,
    "hundredth": 100,
    "thousandth": 1_000,
}
_DECADES = {
    "twenties": 20,
    "thirties": 30,
    "forties": 40,
    "fifties": 50,
    "sixties": 60,
    "seventies": 70,
    "eighties": 80,
    "nineties": 90,
}
_NUMBER_TOKENS = set(_SMALL) | set(_TENS) | set(_SCALES) | set(_ORDINALS)


def _ordinal_suffix(value: int) -> str:
    if 10 <= value % 100 <= 20:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(value % 10, "th")


def _parse_cardinal(tokens: list[str]) -> int | None:
    total = 0
    current = 0
    saw_number = False
    for token in tokens:
        if token == "and":
            continue
        if token in _SMALL:
            current += _SMALL[token]
            saw_number = True
        elif token in _TENS:
            current += _TENS[token]
            saw_number = True
        elif token == "hundred":
            current = max(current, 1) * 100
            saw_number = True
        elif token in {"thousand", "million"}:
            total += max(current, 1) * _SCALES[token]
            current = 0
            saw_number = True
        else:
            return None
    return total + current if saw_number else None


def _number_token_class(token: str) -> str | None:
    """Classify a number word for English cardinal grammar."""
    if token in _ORDINALS:
        return "ordinal"
    if token in _DECADES:
        return "decade"
    if token == "hundred":
        return "hundred"
    if token in _SCALES:
        return "scale"
    if token in _TENS:
        return "tens"
    if token in _SMALL:
        return "unit" if _SMALL[token] < 10 else "teen"
    return None


# Which classes may continue a cardinal. English composes down a descending
# magnitude chain, so "twenty five" is 20+5 while "seven forty seven" is two
# separate numbers rather than 54, and "nine eleven" is 9 and 11 rather than 20.
_MAY_FOLLOW: dict[str | None, set[str]] = {
    None: {"unit", "teen", "tens", "hundred", "scale", "decade", "ordinal"},
    "unit": {"hundred", "scale", "ordinal"},
    "teen": {"hundred", "scale", "ordinal"},
    "tens": {"unit", "hundred", "scale", "ordinal"},
    "hundred": {"unit", "teen", "tens", "scale", "ordinal"},
    "scale": {"unit", "teen", "tens", "hundred", "scale", "ordinal"},
    "decade": set(),
    "ordinal": set(),
}


def _year_group_length(tokens: list[str], start: int) -> int:
    """Length of a spoken-year group at ``start``, or 0 when none applies.

    Years break the descending-magnitude rule on purpose: "nineteen ninety six"
    is 1996, not 19 and 96, and "nineteen forty" is 1940 rather than 19 and 40.
    """
    head = tokens[start]
    remaining = len(tokens) - start
    if head in {"eighteen", "nineteen"}:
        if (
            remaining >= 3
            and tokens[start + 1] in _TENS
            and tokens[start + 2] in _SMALL
            and _SMALL[tokens[start + 2]] < 10
        ):
            return 3
        if remaining >= 2 and (
            tokens[start + 1] in _DECADES
            or tokens[start + 1] in _TENS
            or tokens[start + 1] in _SMALL
        ):
            return 2
    if head == "twenty" and remaining >= 2 and tokens[start + 1] == "twenty":
        return 2
    return 0


def _render_number_groups(span: list[str]) -> list[str] | None:
    """Split a run of number words into valid cardinals and render each."""
    rendered: list[str] = []
    group: list[str] = []
    last_class: str | None = None
    last_scale: int | None = None

    def flush() -> bool:
        nonlocal group, last_class, last_scale
        if not group:
            return True
        text = _render_number_span(group)
        if text is None:
            return False
        rendered.append(text)
        group = []
        last_class = None
        last_scale = None
        return True

    index = 0
    while index < len(span):
        token = span[index]

        if token == "and":
            following = span[index + 1] if index + 1 < len(span) else None
            following_class = _number_token_class(following) if following else None
            if group and following_class in _MAY_FOLLOW[last_class]:
                group.append(token)
                index += 1
                continue
            if not flush():
                return None
            rendered.append("and")
            index += 1
            continue

        year_length = _year_group_length(span, index)
        if year_length:
            if not flush():
                return None
            group = span[index : index + year_length]
            if not flush():
                return None
            index += year_length
            continue

        token_class = _number_token_class(token)
        if token_class is None:
            return None

        allowed = token_class in _MAY_FOLLOW[last_class]
        if allowed and token_class == "scale" and last_scale is not None:
            allowed = _SCALES[token] < last_scale
        if not allowed and not flush():
            return None

        group.append(token)
        last_class = token_class
        if token_class == "scale":
            last_scale = _SCALES[token]
        index += 1

    if not flush():
        return None
    return rendered


def _render_number_span(tokens: list[str]) -> str | None:
    # Common spoken-year and decade forms need different composition from
    # ordinary cardinals: "nineteen forty" is 1940, not 59.
    if (
        len(tokens) == 3
        and tokens[0] in {"eighteen", "nineteen"}
        and tokens[1] in _TENS
        and tokens[2] in _SMALL
        and _SMALL[tokens[2]] < 10
    ):
        return str(_SMALL[tokens[0]] * 100 + _TENS[tokens[1]] + _SMALL[tokens[2]])
    if len(tokens) == 2 and tokens[0] in {"eighteen", "nineteen"}:
        if tokens[1] in _DECADES:
            return f"{_SMALL[tokens[0]] * 100 + _DECADES[tokens[1]]}s"
        second = _SMALL.get(tokens[1], _TENS.get(tokens[1]))
        if second is not None:
            return str(_SMALL[tokens[0]] * 100 + second)
    if tokens == ["twenty", "twenty"]:
        return "2020"

    ordinal_index = next(
        (index for index, token in enumerate(tokens) if token in _ORDINALS), None
    )
    if ordinal_index is not None:
        if ordinal_index != len(tokens) - 1:
            return None
        prefix = _parse_cardinal(tokens[:ordinal_index]) or 0
        ordinal = _ORDINALS[tokens[-1]]
        if tokens[-1] in {"hundredth", "thousandth"}:
            value = max(prefix, 1) * ordinal
        else:
            value = prefix + ordinal
        return f"{value}{_ordinal_suffix(value)}"

    value = _parse_cardinal(tokens)
    return None if value is None else str(value)


def inverse_normalize_number_words(text: str) -> str:
    """Replace unambiguous English number-word spans while preserving other words."""
    words = text.split()
    output: list[str] = []
    index = 0
    while index < len(words):
        token = words[index].lower()
        if token not in _NUMBER_TOKENS:
            output.append(words[index])
            index += 1
            continue

        end = index + 1
        while end < len(words):
            candidate = words[end].lower()
            if candidate in _NUMBER_TOKENS:
                end += 1
                continue
            if (
                candidate == "and"
                and end + 1 < len(words)
                and words[end + 1].lower() in _NUMBER_TOKENS
            ):
                end += 1
                continue
            break
        span = [word.lower() for word in words[index:end]]
        rendered = _render_number_groups(span)
        if rendered is None:
            output.extend(words[index:end])
        else:
            output.extend(rendered)
        index = end
    return " ".join(output)


def format_sft_target_v1(text: str) -> str:
    """Create a conservative display-form SFT target from a lexical transcript.

    This transform preserves all non-number lexical tokens, applies deterministic
    English inverse text normalization, and adds sentence-final punctuation. It
    intentionally does not infer commas or capitalization.
    """
    formatted = re.sub(r"\s+", " ", (text or "")).strip()
    if not formatted:
        return ""
    formatted = inverse_normalize_number_words(formatted)
    if not re.search(r"[.!?][\"')\]]?$", formatted):
        formatted += "."
    return formatted


_TRANSFORMS: dict[str, Callable[[str], str]] = {
    "none": lambda text: text,
    "format_sft_v1": format_sft_target_v1,
}


def transform_training_text(text: str, transform: str) -> str:
    try:
        function = _TRANSFORMS[transform]
    except KeyError as error:
        choices = ", ".join(sorted(_TRANSFORMS))
        raise ValueError(f"Unknown train_text_transform={transform!r}; choose {choices}") from error
    return function(text)
