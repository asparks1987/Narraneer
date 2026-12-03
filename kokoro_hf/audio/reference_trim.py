"""Non-destructive trimming helpers for Audio8 voice references."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def audio_info(path: str | Path) -> tuple[int, int, float]:
    """Return ``(sample_rate, channels, duration)`` for a readable file."""
    with sf.SoundFile(str(path)) as source:
        return int(source.samplerate), int(source.channels), float(len(source) / source.samplerate)


def waveform_peaks(path: str | Path, width: int = 900) -> np.ndarray:
    """Return normalized absolute peak values suitable for a small waveform."""
    width = max(1, int(width))
    with sf.SoundFile(str(path)) as source:
        frames = len(source)
        if not frames:
            return np.zeros(width, dtype=np.float32)
        # Reading a bounded preview keeps a long imported recording responsive.
        source.seek(0)
        data = source.read(min(frames, width * 200), dtype="float32", always_2d=True)
    mono = np.max(np.abs(data), axis=1)
    if len(mono) <= width:
        result = np.zeros(width, dtype=np.float32)
        result[:len(mono)] = mono
        return result
    edges = np.linspace(0, len(mono), width + 1, dtype=int)
    result = np.asarray([np.max(mono[a:b], initial=0.0) for a, b in zip(edges, edges[1:])], dtype=np.float32)
    peak = float(result.max(initial=0.0))
    return result / peak if peak > 0 else result


def trim_wav(source_path: str | Path, destination_path: str | Path,
             start_s: float, end_s: float) -> float:
    """Copy a selected range to a new WAV, preserving the original file.

    The returned value is the written duration. The selection is clamped to
    the source and must contain at least one sample.
    """
    source_path, destination_path = Path(source_path), Path(destination_path)
    with sf.SoundFile(str(source_path)) as source:
        rate = int(source.samplerate)
        start = max(0, min(len(source), int(round(float(start_s) * rate))))
        end = max(start, min(len(source), int(round(float(end_s) * rate))))
        if end <= start:
            raise ValueError("The trim selection must contain audio.")
        source.seek(start)
        data = source.read(end - start, dtype="float32", always_2d=True)
        subtype = source.subtype or "PCM_16"
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(destination_path), data, rate, subtype=subtype, format="WAV")
    return float(end - start) / rate
