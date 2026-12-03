import numpy as np
import soundfile as sf

from kokoro_hf.audio.take_preview import write_take_preview


class Segment:
    def __init__(self, path):
        self.audio_path = str(path)


def test_take_preview_concatenates_and_level_matches(tmp_path):
    first = tmp_path / "a.wav"
    second = tmp_path / "b.wav"
    output = tmp_path / "take.wav"
    sf.write(first, np.full(100, 0.1, dtype=np.float32), 1000)
    sf.write(second, np.full(50, 0.2, dtype=np.float32), 1000)
    seconds = write_take_preview([Segment(first), Segment(second)], output)
    audio, rate = sf.read(output, dtype="float32")
    assert seconds == 0.15
    assert rate == 1000
    assert len(audio) == 150
    assert np.sqrt(np.mean(audio * audio)) > 0.05
