"""Install the optional NVIDIA runtime for the Windows desktop app."""

import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kokoro_hf.installer_support import CUDA_RUNTIME_DIR, installed_profile


WHEELS = (
    "torch @ https://download-r2.pytorch.org/whl/cu128/torch-2.8.0%2Bcu128-cp312-cp312-win_amd64.whl "
    "--hash=sha256:0ad925202387f4e7314302a1b4f8860fa824357f9b1466d7992bf276370ebcff",
    "torchaudio @ https://download-r2.pytorch.org/whl/cu128/torchaudio-2.8.0%2Bcu128-cp312-cp312-win_amd64.whl "
    "--hash=sha256:cce3a60cd9a97f7360c8f95504ac349311fb7d6b9b826135936764f4de5f782d",
)
PROBE = """
import sys
sys.path.insert(0, sys.argv[1])
import torch
import torchaudio
if not torch.cuda.is_available():
    raise SystemExit("PyTorch could not initialize CUDA. Check the NVIDIA GPU and driver.")
torch.ones(4, device="cuda").sum().item()
print(f"CUDA {torch.version.cuda}: {torch.cuda.get_device_name()}")
"""


def main():
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12):
        raise SystemExit("Run this script with KokoroHF's bundled Windows Python 3.12.")
    profile = installed_profile()
    destination = profile / CUDA_RUNTIME_DIR
    profile.mkdir(parents=True, exist_ok=True)
    python = [sys.executable, "-E", "-s", "-B"]
    if destination.exists():
        subprocess.run([*python, "-c", PROBE, str(destination)], check=True)
        return
    with TemporaryDirectory(prefix="pytorch-install-", dir=profile) as temp:
        requirements = Path(temp) / "requirements.txt"
        requirements.write_text("\n".join(WHEELS) + "\n", encoding="ascii")
        staging = Path(temp) / "runtime"
        subprocess.run([*python, "-m", "pip", "install", "--no-compile", "--no-deps",
                        "--require-hashes", "--target", str(staging), "-r", str(requirements)], check=True)
        subprocess.run([*python, "-c", PROBE, str(staging)], check=True)
        staging.rename(destination)
    print("CUDA runtime installed. Reopen KokoroHF and select CUDA under Options > Device.")


if __name__ == "__main__":
    main()
