"""Set up the writable profile before importing application modules."""
import os
import shutil
import sys
import tempfile
from pathlib import Path


CUDA_RUNTIME_DIR = "pytorch-2.8.0-cu128-py312"


def installed_profile():
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    profile = base / "KokoroHF"
    legacy = base / "KokoroGUI"
    # An existing profile may have absolute paths to recordings and voices.
    if not profile.exists() and legacy.is_dir():
        profile = legacy
    return profile


def prepare_installed_profile():
    source = Path(__file__).resolve().parents[1]
    profile = installed_profile()
    blocked = []
    if sys.platform == "win32":
        from kokoro_hf.windows_profile_access import repair_profile_access

        blocked = repair_profile_access(profile.absolute())
    presets = profile / "presets"
    presets.mkdir(parents=True, exist_ok=True)
    default = presets / "Default.json"
    if not default.is_file():
        shutil.copyfile(source / "presets" / default.name, default)
    os.environ["KOKOROHF_INSTALLED"] = "1"
    os.environ.setdefault("HF_HOME", str(profile / "huggingface"))
    cuda_runtime = profile / CUDA_RUNTIME_DIR
    if sys.version_info[:2] == (3, 12) and (cuda_runtime / "torch" / "__init__.py").is_file():
        sys.path.insert(0, str(cuda_runtime))
    os.chdir(profile)
    return blocked


def smoke_test():
    """Exercise the installed native components with no model or network."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import espeakng_loader
    import numpy as np
    import pedalboard
    import sounddevice
    import soundfile as sf
    import torch
    import torchaudio
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    from kokoro_hf.qt.app import QtTTSApp
    from kokoro_hf.qt.settings import save_settings

    assert Path(espeakng_loader.get_library_path()).is_file()
    assert Path(espeakng_loader.get_data_path()).is_dir()
    assert torch.ones(2).sum().item() == 2
    assert torchaudio.functional.resample(torch.zeros(32), 16000, 8000).numel() == 16
    assert sounddevice.get_portaudio_version()[0]
    previous = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="kokorohf-self-test-") as directory:
        os.chdir(directory)
        try:
            output = pedalboard.Pedalboard([])(np.zeros(4410, dtype=np.float32), 44100)
            sf.write("smoke.wav", output, 44100)
            assert sf.info("smoke.wav").frames == 4410
            save_settings("config_qt.json", {"default_engine": "dummy", "show_welcome": False})
            app = QApplication(["KokoroHF installer smoke test"])
            window = QtTTSApp()
            window.show()
            QTimer.singleShot(100, window.close)
            assert app.exec() == 0
        finally:
            os.chdir(previous)
    print("KokoroHF desktop runtime smoke test passed.")
    return 0
