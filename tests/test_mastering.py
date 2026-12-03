import numpy as np

from kokoro_hf.audio.mastering import match_loudness, measure, spoken_word_master


def test_match_loudness_applies_gain_without_crossing_peak_ceiling():
    samples = np.full(1000, 0.05, dtype=np.float32)
    output, report = match_loudness(samples, target_dbfs=-20.0, true_peak_dbfs=-1.0)
    assert report["gain_db"] > 0
    assert abs(measure(output)["rms_dbfs"] - -20.0) < 0.1
    assert measure(output)["peak_dbfs"] <= -1.0 + 1e-5


def test_spoken_word_master_is_opt_in_and_preserves_shape():
    rate = 8000
    samples = np.zeros(rate, dtype=np.float32)
    samples[rate // 4:rate // 2] = 0.8
    processed, report = spoken_word_master(samples, rate)
    assert processed.shape == samples.shape
    assert report["preset"] == "spoken_word"
    assert np.max(np.abs(processed)) < np.max(np.abs(samples))
    same, off_report = spoken_word_master(samples, rate, strength=0)
    assert np.array_equal(same, samples)
    assert off_report["preset"] == "off"
