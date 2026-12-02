"""Derive a filler-free style reference from AMI's verbatim transcripts.

AMI ships only a verbatim transcript, so the format reward's disfluency
component fights its own WER term: removing ``uh`` is a deletion error against
the only reference available.  This module produces the missing second
reference -- the same utterance with fillers removed -- so the two terms can be
scored against different targets:

    content target (WER)     -> the verbatim transcript
    style target (format)    -> ``strip_fillers(...)``

This is the AMI equivalent of DisfluencySpeech's ``transcript_a`` ->
``transcript_b`` relation.  It removes filler tokens only; false starts and
word repetitions are detected and flagged but NOT removed, because doing so
reliably needs annotation AMI does not provide.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Any, Dict

# The exact set evaluation.metrics.format_compliance penalises.
REWARD_FILLERS = ("um", "uh", "erm", "mm", "you know")

# Surface variants AMI actually writes, which normalise onto the set above or
# are unambiguous fillers in conversational speech.
_SINGLE = r"(?:um+|uh+|erm+|mm+|hmm+|mhm+|uh[-\s]?huh|mm[-\s]?hmm|er|eh)"
_SINGLE_RE = re.compile(rf"\b{_SINGLE}\b", re.IGNORECASE)

# "you know" is a filler in "it's, you know, hard" but content in "you know
# what I mean".  Keep it whenever a complementiser or determiner follows.
_YOU_KNOW_RE = re.compile(
    r"\byou\s+know\b(?!\s+(?:what|that|how|why|when|where|who|if|whether|the)\b)",
    re.IGNORECASE,
)

_REPEAT_RE = re.compile(r"\b(\w+)(\s+\1)+\b", re.IGNORECASE)
_PARTIAL_RE = re.compile(r"\b\w+-(?=\s|$)")          # truncated word: "th- the"
_WS_RE = re.compile(r"\s+")


@dataclass
class CleanedReference:
    verbatim: str
    fluent: str
    removed: int           # filler tokens removed
    degenerate: bool       # fluent side is empty -> utterance was only filler
    has_repetition: bool   # uncleaned disfluency still present
    has_partial: bool

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _tidy(text: str) -> str:
    text = _WS_RE.sub(" ", text).strip()
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"^[\s,;:]+", "", text)
    text = re.sub(r"\s*,\s*,", ",", text)
    return text.strip(" ,;:")


def strip_fillers(text: str, *, wide: bool = True) -> CleanedReference:
    """Return the verbatim text alongside a filler-free style reference.

    ``wide=False`` removes only what the reward's own regex matches; the
    default also removes AMI's conversational variants (``mm-hmm``, ``uh-huh``,
    ``hmm``, ``er``, ``eh``).
    """
    original = (text or "").strip()
    pattern = _SINGLE_RE if wide else re.compile(r"\b(?:um|uh|erm|mm)\b", re.IGNORECASE)

    before = len(re.findall(r"\w+", original))
    stripped = pattern.sub(" ", original)
    stripped = _YOU_KNOW_RE.sub(" ", stripped)
    fluent = _tidy(stripped)
    after = len(re.findall(r"\w+", fluent))

    degenerate = not bool(re.search(r"\w", fluent))
    return CleanedReference(
        verbatim=original,
        fluent=original if degenerate else fluent,
        removed=max(before - after, 0),
        degenerate=degenerate,
        has_repetition=bool(_REPEAT_RE.search(original)),
        has_partial=bool(_PARTIAL_RE.search(original)),
    )


def build_ami_dual_reference(rows, *, text_key: str = "text", wide: bool = True):
    """Map AMI rows to records carrying both references."""
    out = []
    for row in rows:
        cleaned = strip_fillers(str(row.get(text_key, "")), wide=wide)
        record = {k: v for k, v in row.items() if k != "audio"}
        record.update(cleaned.as_dict())
        out.append(record)
    return out
