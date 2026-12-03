"""Set up the writable profile before importing application modules."""
import os
import shutil
import sys
import tempfile
from pathlib import Path


CUDA_RUNTIME_DIR = "pytorch-2.8.0-cu128-py312"
LEGACY_USER_UPGRADE_CODE = "{11E81A55-36D1-4817-9936-4D862CAFDB0D}"


def legacy_user_installations():
    """Find old per-user MSI installs visible to the user running Setup."""
    if sys.platform != "win32":
        return []
    import ctypes

    enumerate_product = ctypes.WinDLL("msi.dll", winmode=0x800).MsiEnumRelatedProductsW
    enumerate_product.argtypes = (ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_wchar_p)
    enumerate_product.restype = ctypes.c_uint32
    products = []
    while True:
        product = ctypes.create_unicode_buffer(39)
        result = enumerate_product(LEGACY_USER_UPGRADE_CODE, 0, len(products), product)
        if result == 259:  # ERROR_NO_MORE_ITEMS
            return products
        if result != 0:
            raise OSError(result, "Could not check for a legacy KokoroGUI installation.")
        products.append(product.value)


def installed_profile():
    base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    profile = base / "Narraneer"
    # An existing profile may have absolute paths to recordings and voices.
    if not profile.exists():
        for old_name in ("KokoroHF", "KokoroGUI"):
            legacy = base / old_name
            if legacy.is_dir():
                return legacy
    return profile


def has_nvidia_device():
    if sys.platform != "win32":
        return False
    import ctypes

    try:
        driver = ctypes.WinDLL("nvcuda.dll", winmode=0x800)
        count = ctypes.c_int()
        return driver.cuInit(0) == 0 and driver.cuDeviceGetCount(ctypes.byref(count)) == 0 and count.value > 0
    except OSError:
        return False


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
    os.environ["NARRANEER_INSTALLED"] = "1"
    os.environ.setdefault("HF_HOME", str(profile / "huggingface"))
    enable_installed_cuda_runtime()
    os.chdir(profile)
    return blocked


def cuda_runtime_directory():
    dev_runtime = os.environ.get("NARRANEER_DEV_RUNTIME")
    profile = Path(dev_runtime) if dev_runtime else installed_profile()
    return profile / CUDA_RUNTIME_DIR


def enable_installed_cuda_runtime():
    cuda_runtime = cuda_runtime_directory()
    if sys.version_info[:2] == (3, 12) and (cuda_runtime / "torch" / "__init__.py").is_file():
        path = str(cuda_runtime)
        if path not in sys.path:
            sys.path.insert(0, path)
        return True
    return False


def smoke_test():
    """Exercise the installed native components with no model or network."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import numpy as np
    import sounddevice
    import soundfile as sf
    import torch
    import torchaudio
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    from kokoro_hf.qt.app import QtTTSApp
    from kokoro_hf.qt.settings import save_settings

    assert torch.ones(2).sum().item() == 2
    assert torchaudio.functional.resample(torch.zeros(32), 16000, 8000).numel() == 16
    assert sounddevice.get_portaudio_version()[0]
    previous = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="kokorohf-self-test-") as directory:
        os.chdir(directory)
        try:
            sf.write("smoke.wav", np.zeros(4410, dtype=np.float32), 44100)
            sf.write("smoke.mp3", np.zeros(4410, dtype=np.float32), 44100)
            assert sf.info("smoke.wav").frames == 4410
            save_settings("config_qt.json", {"default_engine": "dummy", "show_welcome": False})
            app = QApplication(["Narraneer installer smoke test"])
            window = QtTTSApp()
            window.show()
            QTimer.singleShot(100, window.close)
            assert app.exec() == 0
        finally:
            os.chdir(previous)
    print("Narraneer desktop runtime smoke test passed.")
    return 0
