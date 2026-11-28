# Windows package third-party software

KokoroGUI retains its Apache-2.0 license. The package includes an independent,
replaceable Python runtime and Python wheels. The Windows requirements lock
identifies the wheels. License files from the runtime and wheels are installed
with them.

- Python 3.12.16 and its bundled libraries are from the
  [Python Build Standalone release](https://github.com/astral-sh/python-build-standalone/releases/tag/20261124).
  The complete [CPython source for this version](https://github.com/python/cpython/tree/v3.12.16)
  is available upstream.
- PySide6 and Qt are distributed as separate, replaceable libraries. The
  [Qt for Python source](https://download.qt.io/official_releases/QtForPython/)
  and [Qt source](https://download.qt.io/official_releases/qt/) are available
  for the version listed in the lock. Keep the package paths and substitute
  compatible rebuilt libraries if you need to modify these components.
- eSpeak NG is included through the espeakng-loader wheel. Its
  [source and build instructions](https://github.com/thewh1teagle/espeakng-loader)
  and [eSpeak NG source](https://github.com/espeak-ng/espeak-ng) are available
  under the applicable licenses.
- The desktop package uses stable CPU wheels from the
  [PyTorch CPU wheel index](https://download.pytorch.org/whl/cpu/).
- The Microsoft Visual C++ runtime DLLs are included from the builder's
  redistributable directory as separate application-local dependencies.

The release includes the build inputs and dependency inventory alongside the
MSI. Model weights are downloaded separately from their model repositories.
