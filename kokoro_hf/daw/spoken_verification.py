"""Advisory verification of rendered speech against the text sent to TTS.

The check deliberately does not block export or pretend that ASR is a proof
of correctness.  It normalizes common punctuation/case differences and
reports likely omissions, repetitions, and unrelated speech so an author can
listen to the flagged clip before delivery.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher

from kokoro_hf.daw.dirty import spoken_text


_WORD = re.compile(r"[\w']+", re.UNICODE)


def normalized_words(text: str) -> list[str]:
    """Return comparable lowercase words, ignoring punctuation and spacing."""
    return [word.casefold() for word in _WORD.findall(text or "")]


@dataclass(frozen=True)
class SpeechVerification:
    expected: str
    heard: str
    score: float
    missing: tuple[str, ...] = ()
    extra: tuple[str, ...] = ()
    unrelated: bool = False

    @property
    def ok(self) -> bool:
        return not self.missing and not self.extra and not self.unrelated

    @property
    def summary(self) -> str:
        if self.ok:
            return "spoken text agrees with the rendered audio"
        parts = []
        if self.unrelated:
            parts.append("audio appears unrelated to the expected text")
        if self.missing:
            parts.append("possibly omitted: " + ", ".join(self.missing[:6]))
        if self.extra:
            parts.append("possibly repeated/extra: " + ", ".join(self.extra[:6]))
        return "; ".join(parts)


def verify_spoken_text(expected: str, heard: str, *, min_score: float = 0.55) -> SpeechVerification:
    """Compare ASR output with resolved spoken text and return an advisory.

    ``min_score`` is intentionally conservative: an ASR engine can change a
    number into words or miss punctuation without making a take unusable.
    """
    expected_words = normalized_words(expected)
    heard_words = normalized_words(heard)
    matcher = SequenceMatcher(a=expected_words, b=heard_words, autojunk=False)
    score = matcher.ratio()
    missing: list[str] = []
    extra: list[str] = []
    for tag, a0, a1, b0, b1 in matcher.get_opcodes():
        if tag in ("delete", "replace"):
            missing.extend(expected_words[a0:a1])
        if tag in ("insert", "replace"):
            extra.extend(heard_words[b0:b1])
    unrelated = bool(expected_words) and (not heard_words or score < min_score)
    return SpeechVerification(expected or "", heard or "", score,
                              tuple(dict.fromkeys(missing)), tuple(dict.fromkeys(extra)), unrelated)


def verify_clip_text(text: str, config: dict, heard: str) -> SpeechVerification:
    """Verify ASR output against the exact lexicon-resolved text for a clip."""
    return verify_spoken_text(spoken_text(text, config), heard)
