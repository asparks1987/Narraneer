"""Post-processing audio FX chain (pitch, volume, time stretch, offline effects, normalize, trim)."""
import logging
import math
import os
import threading

import numpy as np
import scipy.signal
from kokoro_hf.engine.presets import resolve_ir

logger = logging.getLogger(__name__)

# (name, project_dir) pairs already reported missing, so a clip with a
# missing IR logs once, not once per segment.
_warned_missing_irs = set()

# Longest impulse response the chain loads. A real room or hall rings for a
# few seconds; a file past this is a mistake (or a crafted bundle) that
# would be read whole and convolved with every segment. `MAX_IR_SAMPLES`
# bounds a file whose sample rate is absurd: 30 s of 96 kHz stereo.
MAX_IR_SECONDS = 30.0
MAX_IR_SAMPLES = int(MAX_IR_SECONDS * 96000 * 2)
# Loaded IRs, `(path, mtime_ns, size) -> (impulse, rate)` or None for a file
# that was refused, so a render doesn't reread the file for every segment
# and a refused file warns once per version. Kept to the few most recent.
_IR_CACHE_SIZE = 8
_ir_cache: dict = {}
_ir_cache_lock = threading.Lock()


def _load_ir(name, path):
    """`(impulse, rate)` for the IR file at `path`, or None (with a logged
    warning) when it's too long, can't be read, or is empty or silent.
    Memoised by the file's path, mtime and size."""
    try:
        stat = os.stat(path)
    except OSError as e:
        logger.warning("Impulse response %r couldn't be read (%s); convolution reverb skipped", name, e)
        return None
    key = (path, stat.st_mtime_ns, stat.st_size)
    with _ir_cache_lock:
        if key in _ir_cache:
            return _ir_cache[key]
    loaded = _read_ir(name, path)
    with _ir_cache_lock:
        _ir_cache[key] = loaded
        while len(_ir_cache) > _IR_CACHE_SIZE:
            _ir_cache.pop(next(iter(_ir_cache)))
    return loaded


def _read_ir(name, path):
    # Read with soundfile rather than handing Convolution the path: given a
    # file it can't decode, Convolution loads nothing and passes the input
    # through, which the makeup gain would then turn up by 18 dB. Its
    # header is checked against the length cap before any sample is read.
    try:
        import soundfile as sf

        info = sf.info(path)
        if info.samplerate <= 0 or info.frames / info.samplerate > MAX_IR_SECONDS \
                or info.frames * max(1, info.channels) > MAX_IR_SAMPLES:
            logger.warning("Impulse response %r is longer than %g s; convolution reverb skipped",
                           name, MAX_IR_SECONDS)
            return None
        data, ir_rate = sf.read(path, dtype="float32", always_2d=True)
    except Exception as e:  # noqa: BLE001 - an unreadable IR is skipped like a missing one
        logger.warning("Impulse response %r couldn't be read (%s); convolution reverb skipped", name, e)
        return None
    if data.size == 0 or not np.all(np.isfinite(data)) or not np.any(data):
        logger.warning("Impulse response %r is empty or silent; convolution reverb skipped", name)
        return None
    impulse = np.ascontiguousarray(data[:, 0] if data.shape[1] == 1 else data.T)
    impulse.setflags(write=False)
    return impulse, float(ir_rate)

# Pitch range the Generation dock's spinbox allows (see pitch_spin.setRange
# in kokoro_hf/qt/docks/generation_dock.py). A preset's `pitch` bypasses
# that spinbox entirely (presets are untrusted JSON - see
# Claude/SECURITY_AUDIT.md), so both places that turn it into a resample
# factor (here and caching.py's ETA speed compensation) clamp to this range
# first: `2 ** (pitch/12.0)` is otherwise unbounded and can OverflowError or
# attempt a multi-GB scipy.signal.resample allocation at extreme values.
# Trim silence's threshold on |sample|. `wordtiming.silence_bounds` measures
# a segment's onset and tail against the same value at generation time, so
# the trimmed length can be computed without reading the file.
TRIM_THRESHOLD = 0.01

PITCH_SEMITONES_MIN = -12.0
PITCH_SEMITONES_MAX = 12.0

# `time_stretch` factor bounds (1.0 = none, above 1 = faster and shorter).
# Fit to slot stays well inside them; the clamp is for a hand-edited
# document.json, where 0.001 would ask for a thousandfold longer buffer.
TIME_STRETCH_MIN = 0.5
TIME_STRETCH_MAX = 2.0


def clamp_pitch_semitones(pitch_semitones):
    """Coerces `pitch_semitones` to a float and clamps it to the GUI's
    -12..12 range. Falls back to 0.0 (no pitch shift) for a non-numeric
    value rather than raising, matching the existing tolerant `config.get`
    style used throughout this pipeline."""
    try:
        pitch_semitones = float(pitch_semitones)
    except (TypeError, ValueError):
        return 0.0
    return max(PITCH_SEMITONES_MIN, min(PITCH_SEMITONES_MAX, pitch_semitones))


def _apply_convolution(audio, sr, config):
    """The convolution reverb for `config` (grill Q31), or None when there's
    nothing to add: no `convolution_ir`, a mix of 0, or a name that resolves
    to no file (a logged warning, never an exception). The IR is looked up
    by `resolve_ir(name, config["project_dir"])`: the project's
    `fx/ir/<name>.wav` first, then `presets/fx/ir/<name>.wav`. A mix below
    1.0 runs the dry signal and the wet chain in parallel."""
    name = config.get('convolution_ir')
    if not isinstance(name, str) or not name:
        return None
    try:
        mix = min(1.0, max(0.0, float(config.get('convolution_mix', 0.5))))
    except (TypeError, ValueError):
        mix = 0.5
    if mix <= 0.0:
        return None
    project_dir = config.get('project_dir')
    path = resolve_ir(name, project_dir)
    if path is None:
        if (name, project_dir) not in _warned_missing_irs:
            _warned_missing_irs.add((name, project_dir))
            logger.warning("Impulse response %r not found; convolution reverb skipped", name)
        return None
    loaded = _load_ir(name, path)
    if loaded is None:
        return None
    impulse, ir_rate = loaded
    if impulse.ndim > 1:
        impulse = impulse.mean(axis=0)
    if ir_rate != sr:
        impulse = scipy.signal.resample(impulse, max(1, round(len(impulse) * sr / ir_rate)))
    energy = np.linalg.norm(impulse)
    if energy <= 0:
        return None
    wet = scipy.signal.fftconvolve(audio, impulse / energy)[: len(audio)]
    return audio * (1.0 - mix) + wet * mix


def clamp_time_stretch(factor):
    """`factor` as a float clamped to `TIME_STRETCH_MIN..TIME_STRETCH_MAX`;
    1.0 (no stretch) for a missing or non-numeric value."""
    try:
        factor = float(factor)
    except (TypeError, ValueError):
        return 1.0
    if not np.isfinite(factor):
        return 1.0
    return max(TIME_STRETCH_MIN, min(TIME_STRETCH_MAX, factor))


def _db(amount):
    return 10.0 ** (amount / 20.0)


def _filter(audio, sr, cutoff, mode):
    cutoff = np.clip(cutoff, 1.0, sr * 0.49)
    sos = scipy.signal.butter(2, cutoff, btype=mode, fs=sr, output="sos")
    return scipy.signal.sosfilt(sos, audio)


def _echo(audio, sr, seconds, feedback):
    delay = max(1, round(seconds * sr))
    echo = np.zeros_like(audio)
    feedback = np.clip(feedback, -0.97, 0.97)
    for start in range(delay, len(audio), delay):
        end = min(start + delay, len(audio))
        echo[start:end] = audio[start - delay:end - delay] + feedback * echo[start - delay:end - delay]
    return echo


def _modulated_delay(audio, sr, rate, depth, seconds):
    samples = np.arange(len(audio), dtype=float)
    period = np.sin(2 * np.pi * rate * samples / sr)
    offsets = sr * seconds * (1 + depth * period)
    return np.interp(samples - offsets, samples, audio, left=0)


def _compress(audio, sr, threshold, ratio, attack, release):
    target = np.maximum(0.0, 20 * np.log10(np.maximum(np.abs(audio), 1e-9)) - threshold)
    target *= 1 - 1 / max(1.0, ratio)
    # Smooth gain reduction with different time constants on rising and falling levels.
    coefficients = np.exp(-1 / np.maximum(1.0, sr * np.array([attack, release]) / 1000))
    reduction = np.empty_like(target)
    previous = 0.0
    for index, level in enumerate(target):
        coefficient = coefficients[int(level < previous)]
        previous = coefficient * previous + (1 - coefficient) * level
        reduction[index] = previous
    return audio * _db(-reduction)


def _apply_effects(audio, sr, config):
    def value(key, default):
        return config.get(key, default)

    if config.get("distortion_enabled"):
        audio = np.tanh(audio * _db(value("distortion_drive", 25.0)))
    for effect, delay, direction in (("chorus", 0.012, 1), ("phaser", 0.0012, -1)):
        if config.get(f"{effect}_enabled"):
            wet = _modulated_delay(audio, sr, value(f"{effect}_rate", 1.0), value(f"{effect}_depth", 0.5), delay)
            mix = value(f"{effect}_mix", 0.5)
            audio = (1 - mix) * audio + direction * mix * wet
    if config.get("clipping_enabled"):
        threshold = _db(value("clipping_thresh", -6.0))
        audio = np.clip(audio, -threshold, threshold)
    if config.get("bitcrush_enabled"):
        steps = 2 ** max(1.0, value("bitcrush_depth", 8.0) - 1.0)
        audio = np.round(audio * steps) / steps
    if config.get("gsm_enabled"):
        from io import BytesIO
        import soundfile as sf

        gsm = BytesIO()
        narrow = scipy.signal.resample(audio, max(1, round(len(audio) * 8000 / sr)))
        sf.write(gsm, narrow, 8000, format="WAV", subtype="GSM610")
        gsm.seek(0)
        decoded, _ = sf.read(gsm, dtype="float32")
        audio = scipy.signal.resample(decoded[:len(narrow)], len(audio))

    for name, cutoff in (("highpass", 50.0), ("lowpass", 10000.0)):
        if config.get(f"{name}_enabled"):
            audio = _filter(audio, sr, value(f"{name}_freq", cutoff), name)
    for name, cutoff, mode in (("eq_bass", 250, "lowpass"), ("eq_treble", 4000, "highpass")):
        amount = value(name, 0.0)
        if amount:
            audio = audio + (_db(amount) - 1.0) * _filter(audio, sr, cutoff, mode)

    semitones = value("pitch_shift_semitones", 0.0)
    if config.get("pitch_shift_enabled") and semitones:
        from librosa.effects import pitch_shift

        audio = pitch_shift(np.asarray(audio, dtype=np.float32), sr=sr, n_steps=semitones)
    if config.get("delay_enabled"):
        mix = value("delay_mix", 0.5)
        wet = _echo(audio, sr, value("delay_time", 0.5), value("delay_feedback", 0.0))
        audio = (1 - mix) * audio + mix * wet
    if config.get("reverb_enabled"):
        room = value("reverb_room_size", 0.5)
        damping = value("reverb_damping", 0.5)
        wet = sum(_echo(audio, sr, delay * (0.5 + room), 0.3 + room * 0.45)
                  for delay in (0.029, 0.037, 0.041, 0.053)) / 4
        wet = _filter(wet, sr, 9500 - 7500 * damping, "lowpass")
        audio = value("reverb_dry_level", 1.0) * audio + value("reverb_wet_level", 0.3) * wet
    convolved = _apply_convolution(audio, sr, config)
    if convolved is not None:
        audio = convolved

    if config.get("comp_enabled"):
        audio = _compress(audio, sr, value("comp_threshold", -20), value("comp_ratio", 4),
                          value("comp_attack", 1.0), value("comp_release", 100.0))
    if config.get("limiter_enabled"):
        threshold = value("limiter_threshold", -1.0)
        audio = _compress(audio, sr, threshold, 1000, 0.0, value("limiter_release", 100.0))
        audio = np.clip(audio, -_db(threshold), _db(threshold))
    if config.get("gain_enabled"):
        audio = audio * _db(value("gain_db", 0.0))
    return audio


def process_audio(audio, sr, config):
    """The post-processing stage, in the order the numbered comments below
    run: trim silence, volume, pitch (resample), time stretch, the
    offline effects chain, normalize. Reads only `config`, never engine state, so it runs equally
    well inside `process_chunk_task` (the whole-document path) and at read
    time from `kokoro_hf.audio.post.render` (clip playback/export, where FX
    are applied on top of the raw segment file every time the settings
    change). Returns the processed mono float array at the same `sr`."""
    # 1. Trim Silence (Simple threshold)
    if config.get('trim_silence', False):
        threshold = TRIM_THRESHOLD
        # Find first index > threshold
        mask = np.abs(audio) > threshold
        if np.any(mask):
            start = np.argmax(mask)
            end = len(audio) - np.argmax(mask[::-1])
            audio = audio[start:end]

    # 2. Volume / Gain
    vol = config.get('volume', 1.0)
    if vol != 1.0:
        audio = audio * vol

    # 3. Pitch Shift (Resampling)
    pitch_semitones = clamp_pitch_semitones(config.get('pitch', 0.0))
    if pitch_semitones != 0.0:
        factor = 2 ** (pitch_semitones / 12.0)
        new_len = int(len(audio) / factor)
        if new_len > 0:
            try:
                audio = scipy.signal.resample(audio, new_len)
            except Exception as e:
                print(f"Resample failed: {e}")

    # 4. Time stretch: length divided by the factor, pitch kept. Fit to
    # slot sets it on a clip whose engine has no speed control.
    stretch = clamp_time_stretch(config.get('time_stretch', 1.0))
    if stretch != 1.0 and len(audio):
        try:
            from librosa.effects import time_stretch

            stretched = time_stretch(np.asarray(audio, dtype=np.float32), rate=stretch)
            audio = np.asarray(stretched, dtype=np.float32).reshape(-1)
        except Exception as e:
            print(f"Time stretch failed: {e}")

    if config.get("apply_fx", True) and len(audio):
        audio = _apply_effects(audio, sr, config)

    # 6. Normalization
    if config.get('normalize', False) and len(audio):
        peak = np.max(np.abs(audio))
        if peak > 0:
            target_peak = 0.98
            audio = audio / peak * target_peak

    return audio


class AudioFXMixin:
    def process_audio(self, audio, sr, config):
        return process_audio(audio, sr, config)
