"""Checks performed on the file that was actually written by Export."""
from __future__ import annotations

import math
import os
import json
import subprocess


def check_file(path: str, expected_duration_s: float | None = None,
               expected_sample_rate: int | None = None) -> dict:
    """Measure a playable export and return findings without raising.

    The check is intentionally advisory: an encoder may legitimately change
    sample rate or duration by a small amount.  Unreadable files are reported
    as a finding rather than making the completed export disappear.
    """
    report = {
        "path": path,
        "ok": False,
        "available": os.path.isfile(path),
        "duration_s": None,
        "sample_rate": None,
        "channels": None,
        "rms_dbfs": None,
        "peak_dbfs": None,
        "findings": [],
    }
    if not report["available"]:
        report["findings"].append("output file was not created")
        return report
    try:
        import numpy as np
        import soundfile as sf

        info = sf.info(path)
        report["sample_rate"] = int(info.samplerate)
        report["channels"] = int(info.channels)
        report["duration_s"] = float(info.frames) / float(info.samplerate or 1)
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        if audio.size:
            flat = np.asarray(audio, dtype=np.float32).reshape(-1)
            rms = float(np.sqrt(np.mean(np.square(flat), dtype=np.float64)))
            peak = float(np.max(np.abs(flat), initial=0.0))
            report["rms_dbfs"] = 20.0 * math.log10(max(rms, 1e-6))
            report["peak_dbfs"] = 20.0 * math.log10(max(peak, 1e-6))
            if peak > 1.0:
                report["findings"].append("samples exceed 0 dBFS")
            if peak == 0.0:
                report["findings"].append("file is silent")
        if expected_sample_rate and int(rate) != int(expected_sample_rate):
            report["findings"].append(
                f"sample rate is {int(rate)} Hz (expected {int(expected_sample_rate)} Hz)"
            )
        if expected_duration_s is not None and abs(report["duration_s"] - float(expected_duration_s)) > 0.25:
            report["findings"].append(
                f"duration is {report['duration_s']:.2f}s (expected about {float(expected_duration_s):.2f}s)"
            )
        report["ok"] = not report["findings"]
    except Exception as error:  # noqa: BLE001 - delivery checks must not hide an export
        # libsndfile cannot inspect AAC-in-MP4 containers (the format used by
        # M4B). Probe those files with FFprobe instead so a successful encode
        # is still independently checked for an audio stream, duration, rate,
        # channels, and an AAC codec.
        if os.path.splitext(path)[1].lower() not in (".m4b", ".m4a", ".mp4"):
            report["findings"].append(f"could not inspect file: {error}")
        else:
            try:
                ffprobe = "ffprobe.exe" if os.name == "nt" else "ffprobe"
                result = subprocess.run(
                    [ffprobe, "-v", "error", "-show_entries",
                     "format=format_name,duration:stream=codec_type,codec_name,sample_rate,channels",
                     "-of", "json", path],
                    check=True, capture_output=True, text=True,
                )
                data = json.loads(result.stdout or "{}")
                streams = [stream for stream in data.get("streams", [])
                           if stream.get("codec_type") == "audio"]
                if not streams:
                    report["findings"].append("M4B contains no audio stream")
                else:
                    stream = streams[0]
                    report["sample_rate"] = int(stream.get("sample_rate") or 0) or None
                    report["channels"] = int(stream.get("channels") or 0) or None
                    report["duration_s"] = float(data.get("format", {}).get("duration") or 0.0)
                    if str(stream.get("codec_name", "")).lower() != "aac":
                        report["findings"].append(
                            f"M4B audio codec is {stream.get('codec_name', 'unknown')} (expected AAC)"
                        )
                    if expected_sample_rate and report["sample_rate"] != int(expected_sample_rate):
                        report["findings"].append(
                            f"sample rate is {report['sample_rate']} Hz (expected {int(expected_sample_rate)} Hz)"
                        )
                    if expected_duration_s is not None and abs(report["duration_s"] - float(expected_duration_s)) > 0.25:
                        report["findings"].append(
                            f"duration is {report['duration_s']:.2f}s (expected about {float(expected_duration_s):.2f}s)"
                        )
                report["container"] = str(data.get("format", {}).get("format_name", ""))
                report["ok"] = not report["findings"]
            except Exception as probe_error:  # noqa: BLE001
                report["findings"].append(f"could not inspect M4B with FFprobe: {probe_error}")
    return report
