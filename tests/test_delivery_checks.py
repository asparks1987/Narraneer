import numpy as np
import soundfile as sf

from kokoro_hf.audio.delivery_checks import check_file


def test_delivery_check_measures_written_audio(tmp_path):
    path = tmp_path / "chapter.wav"
    sf.write(path, np.full((8000, 1), 0.25, dtype=np.float32), 8000)

    report = check_file(str(path), expected_duration_s=1.0, expected_sample_rate=8000)

    assert report["ok"] is True
    assert report["duration_s"] == 1.0
    assert report["sample_rate"] == 8000
    assert report["channels"] == 1
    assert report["findings"] == []


def test_delivery_check_reports_missing_output(tmp_path):
    report = check_file(str(tmp_path / "missing.wav"))

    assert report["ok"] is False
    assert "output file was not created" in report["findings"]


def test_delivery_check_uses_ffprobe_for_m4b(tmp_path, monkeypatch):
    from kokoro_hf.audio import delivery_checks

    path = tmp_path / "book.m4b"
    path.write_bytes(b"container")

    class ProbeResult:
        stdout = '{"format":{"format_name":"mov,mp4,m4a,3gp,3g2,mj2","duration":"12.0"},"streams":[{"codec_type":"audio","codec_name":"aac","sample_rate":"24000","channels":2}]}'

    monkeypatch.setattr(delivery_checks.subprocess, "run", lambda *args, **kwargs: ProbeResult())
    report = delivery_checks.check_file(str(path), expected_duration_s=12.0, expected_sample_rate=24000)

    assert report["ok"] is True
    assert report["duration_s"] == 12.0
    assert report["container"].startswith("mov,mp4")
