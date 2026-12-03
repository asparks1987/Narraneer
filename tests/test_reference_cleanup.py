import numpy as np
import soundfile as sf

from kokoro_hf.audio.reference_cleanup import clean_wav


def test_clean_wav_preserves_source_and_trims_silence(tmp_path):
    rate = 8000
    source = tmp_path / "source.wav"
    destination = tmp_path / "clean.wav"
    tone = 0.2 * np.sin(2 * np.pi * 220 * np.arange(rate) / rate).astype(np.float32)
    sf.write(source, np.concatenate([np.zeros(rate // 4), tone, np.zeros(rate // 4)]), rate)

    clean_wav(source, destination, rumble=False, hum=False, trim_silence=True, padding_s=0.02)
    original, original_rate = sf.read(source, dtype="float32")
    cleaned, cleaned_rate = sf.read(destination, dtype="float32")

    assert original_rate == cleaned_rate == rate
    assert len(cleaned) < len(original)
    assert len(cleaned) > rate
    assert np.allclose(original[: rate // 8], 0.0, atol=1e-4)


def test_clean_wav_can_disable_all_processing(tmp_path):
    rate = 8000
    source = tmp_path / "source.wav"
    destination = tmp_path / "clean.wav"
    samples = np.full(rate, 0.1, dtype=np.float32)
    sf.write(source, samples, rate)

    clean_wav(source, destination, rumble=False, hum=False, trim_silence=False)
    cleaned, _ = sf.read(destination, dtype="float32")
    assert len(cleaned) == len(samples)
    assert np.max(np.abs(cleaned - samples)) < 2e-4
