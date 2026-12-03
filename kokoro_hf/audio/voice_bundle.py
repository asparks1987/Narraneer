"""Portable, credential-free bundles for Audio8 voice references."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


FORMAT = 1


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def create_bundle(wav_path: str | Path, transcript: str, destination: str | Path, name: str) -> Path:
    """Write one reference WAV and transcript to a portable ZIP bundle."""
    wav = Path(wav_path).read_bytes()
    if not wav:
        raise ValueError("The reference WAV is empty.")
    name = Path(name).name.strip()
    if not name:
        raise ValueError("A voice reference name is required.")
    transcript = str(transcript).strip()
    if not transcript:
        raise ValueError("A voice reference transcript is required.")
    manifest = {
        "format": FORMAT,
        "name": name,
        "wav_sha256": _digest(wav),
        "contains_credentials": False,
    }
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
        archive.writestr("reference.wav", wav)
        archive.writestr("transcript.txt", transcript + "\n")
    return destination


def read_bundle(bundle_path: str | Path) -> tuple[str, bytes, str]:
    """Validate and read a bundle as ``(name, wav_bytes, transcript)``."""
    with ZipFile(bundle_path) as archive:
        required = {"manifest.json", "reference.wav", "transcript.txt"}
        names = set(archive.namelist())
        if not required.issubset(names):
            raise ValueError("This file is not a Narraneer voice bundle.")
        try:
            manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("The voice bundle manifest is invalid.") from error
        if manifest.get("format") != FORMAT or manifest.get("contains_credentials") is not False:
            raise ValueError("This voice bundle format is not supported.")
        name = Path(str(manifest.get("name", ""))).name.strip()
        wav = archive.read("reference.wav")
        transcript = archive.read("transcript.txt").decode("utf-8").strip()
        if not name or not transcript or _digest(wav) != manifest.get("wav_sha256"):
            raise ValueError("The voice bundle failed its integrity check.")
        return name, wav, transcript


def import_bundle(bundle_path: str | Path, destination_dir: str | Path) -> tuple[str, Path, str]:
    """Validate a bundle and materialize its WAV in a private temp folder."""
    name, wav, transcript = read_bundle(bundle_path)
    folder = Path(destination_dir)
    folder.mkdir(parents=True, exist_ok=True)
    wav_path = folder / "reference.wav"
    wav_path.write_bytes(wav)
    return name, wav_path, transcript
