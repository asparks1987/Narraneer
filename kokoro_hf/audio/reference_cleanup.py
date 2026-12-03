"""Conservative, opt-in cleanup for Audio8 voice reference recordings."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.signal
import soundfile as sf


def clean_wav(source, destination, *, rumble=True, hum=True, hum_hz=60.0,
              trim_silence=True, threshold=0.01, padding_s=0.04) -> str:
    """Write a cleaned copy and return its path.

    The source is never modified. Filters are deliberately gentle (second
    order, zero-phase) and cleanup is skipped for empty or silent recordings.
    """
    source, destination = Path(source), Path(destination)
    audio, rate = sf.read(str(source), dtype="float32", always_2d=True)
    if audio.size == 0:
        raise ValueError("The reference recording is empty.")
    if not np.all(np.isfinite(audio)):
        raise ValueError("The reference recording contains invalid samples.")
    work = np.asarray(audio, dtype=np.float32)
    if rumble and rate > 160:
        cutoff = min(85.0, rate * 0.2)
        sos = scipy.signal.butter(2, cutoff, btype="highpass", fs=rate, output="sos")
        work = scipy.signal.sosfiltfilt(sos, work, axis=0).astype(np.float32)
    if hum and rate > max(120, hum_hz * 2.2):
        b, a = scipy.signal.iirnotch(float(hum_hz), 24.0, fs=rate)
        work = scipy.signal.filtfilt(b, a, work, axis=0).astype(np.float32)
    if trim_silence:
        level = np.max(np.abs(work), axis=1)
        active = np.flatnonzero(level >= float(threshold))
        if active.size:
            pad = round(max(0.0, float(padding_s)) * rate)
            start = max(0, int(active[0]) - pad)
            end = min(len(work), int(active[-1]) + pad + 1)
            work = work[start:end]
    destination.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(destination), np.clip(work, -1.0, 1.0), rate, subtype="PCM_16")
    return str(destination)
