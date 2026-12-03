"""Conservative, previewable cleanup for extracted book text."""
from __future__ import annotations

import re
from collections import Counter


def cleanup_text(text: str, *, hyphenation=True, line_wraps=True, repeated_lines=True) -> tuple[str, int]:
    """Return cleaned text and the number of transformations applied.

    Cleanup is deliberately conservative: blank lines remain paragraph
    boundaries, and repeated-line removal only removes short lines repeated
    at least twice in the same section.
    """
    value = str(text).replace("\r\n", "\n").replace("\r", "\n")
    changes = 0
    if hyphenation:
        value, count = re.subn(r"(?<=\w)-\n(?=\w)", "", value)
        changes += count
    if line_wraps:
        value, count = re.subn(r"(?<=[^\n])\n(?=[^\n])", " ", value)
        changes += count
    if repeated_lines:
        lines = value.split("\n")
        normalized = [line.strip().casefold() for line in lines]
        counts = Counter(line for line in normalized if 0 < len(line) <= 80)
        remove = {line for line, count in counts.items() if count >= 2 and not line.endswith((".", "!", "?", ":"))}
        kept = []
        for line, key in zip(lines, normalized):
            if key in remove:
                changes += 1
            else:
                kept.append(line)
        value = "\n".join(kept)
    return value, changes


def cleanup_sections(sections, **options):
    """Apply the selected cleanup options to ``[(title, text), ...]``."""
    return [(title, cleanup_text(text, **options)[0]) for title, text in sections]


def cleanup_count(sections, **options) -> int:
    return sum(cleanup_text(text, **options)[1] for _title, text in sections)
