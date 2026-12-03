"""Conservative spoken-word mastering helpers used by export.

This is gain matching, not a compressor: it preserves the waveform's
dynamics and only applies one scalar gain, then protects the requested true-
peak approximation using the sampled peak.  It is deliberately dependency
free so it works in the portable runtime.
"""
from __future__ import annotations

import math

import numpy as np
import scipy.signal


def measure(samples: np.ndarray) -> dict:
    """Return RMS dBFS and sampled peak dBFS for mono or multichannel audio."""
    audio = np.asarray(samples, dtype=np.float32)
    if audio.size == 0:
        return {"rms_dbfs": -120.0, "peak_dbfs": -120.0}
    flat = audio.reshape(-1)
    rms = float(np.sqrt(np.mean(np.square(flat), dtype=np.float64)))
    peak = float(np.max(np.abs(flat), initial=0.0))
    return {
        "rms_dbfs": 20.0 * math.log10(max(rms, 1e-6)),
        "peak_dbfs": 20.0 * math.log10(max(peak, 1e-6)),
    }


def match_loudness(samples: np.ndarray, target_dbfs: float = -20.0,
                   true_peak_dbfs: float = -1.0) -> tuple[np.ndarray, dict]:
    """Gain-match audio and enforce a sampled true-peak ceiling.

    Returns ``(audio, report)``. Silence is left unchanged. The report
    contains before/after measurements and the applied gain in dB.
    """
    audio = np.asarray(samples, dtype=np.float32)
    before = measure(audio)
    if audio.size == 0 or before["rms_dbfs"] <= -119.9:
        return audio.copy(), {"before": before, "after": before, "gain_db": 0.0}
    gain_db = float(target_dbfs) - before["rms_dbfs"]
    peak_limit = 10.0 ** (float(true_peak_dbfs) / 20.0)
    peak = float(np.max(np.abs(audio), initial=0.0))
    if peak > 0:
        gain_db = min(gain_db, 20.0 * math.log10(peak_limit / peak))
    gain = 10.0 ** (gain_db / 20.0)
    out = (audio * gain).astype(np.float32, copy=False)
    after = measure(out)
    return out, {"before": before, "after": after, "gain_db": gain_db}


def spoken_word_master(samples: np.ndarray, sample_rate: int, *, strength: float = 0.65) -> tuple[np.ndarray, dict]:
    """Apply a restrained spoken-word cleanup pass.

    It removes sub-voice rumble, gently compresses peaks, and attenuates only
    a detected high-frequency sibilance band. The pass is intentionally
    conservative and is opt-in from Export; ``strength=0`` is a no-op.
    """
    audio = np.asarray(samples, dtype=np.float32)
    if audio.size == 0 or strength <= 0:
        return audio.copy(), {"preset": "off", "before": measure(audio), "after": measure(audio)}
    strength = float(np.clip(strength, 0.0, 1.0))
    original_shape = audio.shape
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    rate = max(1000, int(sample_rate))
    highpass = scipy.signal.butter(2, min(75.0, rate * 0.2), btype="highpass", fs=rate, output="sos")
    filtered = scipy.signal.sosfiltfilt(highpass, audio, axis=0).astype(np.float32)
    # A transparent peak compressor, shared across channels by a mono
    # envelope so the stereo image does not wobble.
    envelope = np.maximum(np.abs(mono), 1e-6)
    attack = max(1, round(rate * 0.008))
    release = max(attack, round(rate * 0.08))
    smooth = scipy.ndimage.uniform_filter1d(envelope, size=attack, mode="nearest")
    target = np.minimum(1.0, 0.72 / np.maximum(smooth, 0.72))
    target = scipy.ndimage.uniform_filter1d(target, size=release, mode="nearest")
    target = 1.0 - strength * (1.0 - target)
    filtered = filtered * target[:, None] if filtered.ndim == 2 else filtered * target
    # Gentle de-essing: detect energy in the consonant band and attenuate
    # only that band when it crosses a speech-level threshold.
    upper = min(9000.0, rate * 0.45)
    if upper > 4600.0:
        bandpass = scipy.signal.butter(2, [4500.0, upper], btype="bandpass", fs=rate, output="sos")
        hiss = scipy.signal.sosfiltfilt(bandpass, filtered, axis=0).astype(np.float32)
        hiss_mono = hiss.mean(axis=1) if hiss.ndim == 2 else hiss
        hiss_env = scipy.ndimage.uniform_filter1d(np.abs(hiss_mono), size=max(1, round(rate * 0.008)),
                                                  mode="nearest")
        amount = np.clip((hiss_env - 0.06) / 0.18, 0.0, 1.0) * (0.35 * strength)
        hiss_gain = 1.0 - amount
        filtered = filtered - hiss * (1.0 - hiss_gain[:, None] if hiss.ndim == 2 else 1.0 - hiss_gain)
    after = measure(filtered)
    return filtered.reshape(original_shape).astype(np.float32), {
        "preset": "spoken_word", "before": measure(audio), "after": after,
    }
