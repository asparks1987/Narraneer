# Contribute to Narraneer

Use Python 3.12 and follow the [source installation](README.md#run-from-source). Install `requirements-test.txt` and `requirements-legacy.txt` for the full suite, including compatibility tests for the original Kokoro engine. Run `python -m pytest`. For headless Qt, set `QT_QPA_PLATFORM=offscreen`.

Describe the user-visible behavior in pull requests and list the checks you ran. Keep model downloads out of routine tests. For an engine extension, start with the interfaces in `kokoro_hf/engines/base.py`. Existing engine IDs and project fields are compatibility interfaces.

Keep the [third-party inventory](packaging/windows/THIRD-PARTY.md) current when changing the installer payload. Do not commit credentials, reference voices, or model weights.
