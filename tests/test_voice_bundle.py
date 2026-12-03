import numpy as np
import soundfile as sf

from kokoro_hf.audio.voice_bundle import create_bundle, read_bundle


def test_voice_bundle_round_trip_and_integrity(tmp_path):
    wav = tmp_path / "reference.wav"
    bundle = tmp_path / "voice.narraneer-voice"
    sf.write(wav, np.zeros(100, dtype=np.float32), 1000)
    create_bundle(wav, "A short reference.", bundle, "Narrator")

    name, audio, transcript = read_bundle(bundle)

    assert name == "Narrator"
    assert audio.startswith(b"RIFF")
    assert transcript == "A short reference."


def test_voice_bundle_rejects_tampered_audio(tmp_path):
    wav = tmp_path / "reference.wav"
    bundle = tmp_path / "voice.narraneer-voice"
    sf.write(wav, np.zeros(100, dtype=np.float32), 1000)
    create_bundle(wav, "Reference.", bundle, "Narrator")
    from zipfile import ZIP_DEFLATED, ZipFile
    with ZipFile(bundle, "a", compression=ZIP_DEFLATED) as archive:
        archive.writestr("reference.wav", b"not audio")

    try:
        read_bundle(bundle)
    except ValueError as error:
        assert "integrity" in str(error)
    else:
        raise AssertionError("tampered bundle was accepted")
