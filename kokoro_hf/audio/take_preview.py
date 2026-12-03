"""Level-matched temporary previews for parked narration takes."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf


def write_take_preview(segments, destination: str | Path) -> float:
    """Concatenate a take's segments, level-match it, and write a WAV."""
    parts, rate = [], None
    for segment in segments:
        path = getattr(segment, "audio_path", None)
        if not path or not Path(path).is_file():
            continue
        data, current_rate = sf.read(path, dtype="float32", always_2d=True)
        if rate is None:
            rate = int(current_rate)
        if int(current_rate) != rate:
            raise ValueError("Take segments use different sample rates.")
        parts.append(data.mean(axis=1).astype(np.float32))
    if not parts or rate is None:
        raise ValueError("This take has no playable audio.")
    audio = np.concatenate(parts)
    rms = float(np.sqrt(np.mean(audio * audio)))
    if rms > 1e-7:
        audio = audio * (10 ** (-20 / 20) / rms)
    peak = float(np.max(np.abs(audio), initial=0.0))
    if peak > 0.98:
        audio *= 0.98 / peak
    destination = Path(destination)
    sf.write(destination, audio, rate, subtype="PCM_16")
    return len(audio) / rate
