"""Take-specific approval fingerprints for the review workflow."""
from __future__ import annotations

from kokoro_hf.daw.dirty import spoken_text


def capture(document, clip, config: dict) -> dict:
    """Capture the active take and spoken input an author approved."""
    return {
        "take": int((clip.overrides or {}).get("take", 0) or 0),
        "spoken_text": spoken_text(document.clip_text(clip), config or {}),
        "segments": [
            {"text": segment.text, "cache_key": segment.cache_key,
             "audio_path": segment.audio_path}
            for segment in clip.segments
        ],
    }


def matches(document, clip, config: dict) -> bool:
    """Whether the clip still contains exactly the approved take/input."""
    approval = (clip.extra or {}).get("approval")
    return isinstance(approval, dict) and approval == capture(document, clip, config)


def stale(document, clip, config: dict) -> bool:
    """True when an approved clip has changed since it was approved."""
    return clip.status == "approved" and not matches(document, clip, config)
