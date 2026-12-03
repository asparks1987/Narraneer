import numpy as np
import soundfile as sf

from kokoro_hf.audio.reference_trim import audio_info, trim_wav, waveform_peaks


def test_trim_wav_preserves_source_and_selected_range(tmp_path):
    source = tmp_path / "source.wav"
    trimmed = tmp_path / "trimmed.wav"
    rate = 1000
    original = np.linspace(-0.8, 0.8, rate * 3, dtype=np.float32)
    sf.write(source, original, rate, subtype="PCM_16")

    duration = trim_wav(source, trimmed, 0.5, 2.25)

    assert duration == 1.75
    assert audio_info(source)[2] == 3.0
    data, output_rate = sf.read(trimmed, dtype="float32")
    assert output_rate == rate
    assert len(data) == 1750
    assert np.allclose(data, original[500:2250], atol=2 / 32768)


def test_waveform_peaks_is_bounded_and_normalized(tmp_path):
    source = tmp_path / "source.wav"
    sf.write(source, np.sin(np.linspace(0, 20, 5000)).astype(np.float32), 1000)
    peaks = waveform_peaks(source, width=32)
    assert len(peaks) == 32
    assert peaks.max() == 1.0
    assert np.all(peaks >= 0)
