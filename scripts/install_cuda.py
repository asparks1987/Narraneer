"""Install the optional NVIDIA runtime after the user accepts NVIDIA's terms."""

import argparse
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kokoro_hf.installer_support import cuda_runtime_directory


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--accept-nvidia-terms", action="store_true")
    if not parser.parse_args().accept_nvidia_terms:
        parser.error("Review the CUDA Toolkit and cuDNN terms in Narraneer's GPU setup before accepting.")
    if sys.platform != "win32" or sys.version_info[:2] != (3, 12):
        raise SystemExit("GPU setup requires Windows and Python 3.12.")
    destination = cuda_runtime_directory()
    destination.parent.mkdir(parents=True, exist_ok=True)
    python = [str(Path(sys.executable).with_name("python.exe")), "-E", "-s", "-B"]
    if destination.exists():
        subprocess.run([*python, "-c", PROBE, str(destination)], check=True)
        return
    with TemporaryDirectory(prefix="pytorch-install-", dir=destination.parent) as temp:
        requirements = Path(temp) / "requirements.txt"
        requirements.write_text("\n".join(WHEELS) + "\n", encoding="ascii")
        staging = Path(temp) / "runtime"
        subprocess.run([*python, "-m", "pip", "install", "--no-compile", "--no-deps",
                        "--require-hashes", "--target", str(staging), "-r", str(requirements)], check=True)
        subprocess.run([*python, "-c", PROBE, str(staging)], check=True)
        try:
            staging.rename(destination)
        except OSError:
            if not destination.is_dir():
                raise
            subprocess.run([*python, "-c", PROBE, str(destination)], check=True)
    print("CUDA runtime installed. Reopen Narraneer and select CUDA under Options > Device.")


if __name__ == "__main__":
    main()
