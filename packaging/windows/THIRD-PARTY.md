# Narraneer Windows dependency notices

Narraneer’s application source is Apache-2.0 and includes work from Coffee Method. The MSI ships a hash-locked CPU runtime. See [requirements.lock](requirements.lock) for versions and the license files installed alongside the packages.

- [Python Build Standalone](https://github.com/astral-sh/python-build-standalone/releases/tag/20261124) supplies the Python distribution. [CPython 3.12.16 source](https://github.com/python/cpython/tree/v3.12.16).
- PySide6 and Qt are separately replaceable. [Qt for Python source distributions](https://download.qt.io/official_releases/QtForPython/) · [Qt source distributions](https://download.qt.io/official_releases/qt/6.11/6.11.2/) · [Qt LGPL obligations](https://www.qt.io/development/open-source-lgpl-obligations).
- PyAV and Qt Multimedia include separate FFmpeg builds. [PyAV 19.0.2 source and build files](https://github.com/PyAV-Org/PyAV/tree/v19.0.2) · [FFmpeg licensing](https://ffmpeg.org/legal.html). Verify matching FFmpeg source, build configuration, and notices against the shipped binaries before release.
- SoundFile ships libsndfile and may include codec libraries. [SoundFile source](https://github.com/bastibe/python-soundfile/tree/0.13.1) · [libsndfile source](https://github.com/libsndfile/libsndfile).
- The bundled CPU wheels come from the [PyTorch CPU index](https://download.pytorch.org/whl/cpu/). Microsoft app-local DLLs are included under the applicable [Visual C++ redistribution terms](https://learn.microsoft.com/en-us/cpp/windows/redistributing-visual-cpp-files).
- Windows GPU setup requests consent to the [NVIDIA CUDA Toolkit agreement](https://docs.nvidia.com/cuda/archive/12.8.0/pdf/EULA.pdf) and [cuDNN agreement](https://docs.nvidia.com/deeplearning/cudnn/latest/sla/index.html) before downloading the optional runtime.
- Model weights download on first use. [Pinned Audio8 TTS Preview 0.6B](https://huggingface.co/Edge0/Audio8-TTS-Preview-0.6b/tree/20e519d6e2c485ea1544f95f1fcaa6de6712bfc2) is Apache-2.0. Optional [Audio8 ASR](https://huggingface.co/Edge0/Audio8-ASR-0.1B) is CC BY-NC 4.0. Whisper is the default transcription option.
- The legacy source-only Kokoro dependencies include GPL phonemizer and eSpeak NG components. They are outside the desktop MSI.
