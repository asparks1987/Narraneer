"""Quick, deterministic checks for Audio8 voice-reference recordings."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import soundfile as sf


@dataclass(frozen=True)
class ReferenceQuality:
    duration: float
    peak: float
    rms: float
    silence_ratio: float
    clipped_ratio: float
    noise_floor: float

    @property
    def warnings(self) -> tuple[str, ...]:
        findings = []
        if self.clipped_ratio >= 0.001 or self.peak >= 0.999:
            findings.append("clipping detected; lower the microphone gain")
        if self.rms < 0.03:
            findings.append("recording is very quiet; raise the microphone level")
        if self.silence_ratio >= 0.35:
            findings.append("a lot of the recording is silence; trim pauses or record more closely")
        if (self.silence_ratio >= 0.02 and self.noise_floor >= 0.02
                and self.noise_floor / max(self.rms, 1e-9) >= 0.35):
            findings.append("steady background noise may reduce cloning quality")
        return tuple(findings)


def analyze_reference(path: str) -> ReferenceQuality:
    """Analyze mono-equivalent float audio without changing the source file."""
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(audio) or rate <= 0:
        raise ValueError("The reference WAV contains no audio.")
    samples = np.mean(audio, axis=1)
    absolute = np.abs(samples)
    peak = float(np.max(absolute, initial=0.0))
    rms = float(np.sqrt(np.mean(np.square(samples), dtype=np.float64)))
    frame_size = max(1, int(rate * 0.02))
    frames = np.array([np.sqrt(np.mean(np.square(frame), dtype=np.float64))
                       for frame in np.array_split(samples, max(1, len(samples) // frame_size))])
    threshold = max(0.008, rms * 0.12)
    silence_ratio = float(np.mean(frames < threshold)) if len(frames) else 1.0
    clipped_ratio = float(np.mean(absolute >= 0.999))
    noise_floor = float(np.percentile(frames, 20)) if len(frames) else 0.0
    return ReferenceQuality(
        duration=len(samples) / rate,
        peak=peak,
        rms=rms,
        silence_ratio=silence_ratio,
        clipped_ratio=clipped_ratio,
        noise_floor=noise_floor,
    )


def quality_summary(result: ReferenceQuality) -> str:
    details = (f"{result.duration:.1f}s · peak {result.peak:.2f} · RMS {result.rms:.3f} · "
               f"silence {result.silence_ratio:.0%}")
    if result.warnings:
        return "Audio check: " + details + ". Warnings: " + "; ".join(result.warnings) + "."
    return "Audio check: " + details + ". Looks suitable for a voice reference."
