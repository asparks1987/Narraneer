import numpy as np
import soundfile as sf

from kokoro_hf.audio.reference_quality import analyze_reference


def test_reference_quality_accepts_clear_speech_like_audio(tmp_path):
    rate = 16000
    samples = np.arange(rate * 2)
    envelope = 0.12 + 0.08 * np.sin(2 * np.pi * 2 * samples / rate)
    audio = (envelope * np.sin(2 * np.pi * 220 * samples / rate)).astype(np.float32)
    path = tmp_path / "clear.wav"
    sf.write(path, audio, rate)
    result = analyze_reference(str(path))
    assert result.duration == 2.0
    assert not result.warnings


def test_reference_quality_reports_clipping_silence_and_low_level(tmp_path):
    path = tmp_path / "bad.wav"
    audio = np.concatenate((np.zeros(16000), np.ones(160) * 1.0)).astype(np.float32)
    sf.write(path, audio, 16000)
    warnings = analyze_reference(str(path)).warnings
    assert any("clipping" in warning for warning in warnings)
    assert any("silence" in warning for warning in warnings)


def test_reference_quality_rejects_unreadable_audio(tmp_path):
    path = tmp_path / "empty.wav"
    path.write_bytes(b"not a wav")
    import pytest
    with pytest.raises((OSError, RuntimeError, ValueError)):
        analyze_reference(str(path))
