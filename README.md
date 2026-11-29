# KokoroHF

[![Tests](https://github.com/asparks1987/KokoroHF/actions/workflows/tests.yml/badge.svg)](https://github.com/asparks1987/KokoroHF/actions/workflows/tests.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)

A text-based audio workflow. Edit the words and the audio follows: write or import a transcript,
give each line a character, and the clips land on a timeline you can mix and export. Change a word
and only that clip generates again. It runs locally on [Kokoro](https://github.com/hexgrad/kokoro),
with Audio8 voice cloning built in as a second engine. KokoroHF is a distribution of
[CoffeeMethod’s KokoroGUI](https://github.com/CoffeeMethod/KokoroGUI) with a Windows installer
and optional private Hugging Face rendering.

[Windows releases and checksums](https://github.com/asparks1987/KokoroHF/releases)
· [Installation and audiobook guide](https://asparks1987.github.io/KokoroHF/install.html)

<img width="1600" height="1000" alt="KokoroHF 4.0: transcript and settings tabs over a seconds-axis timeline and transport, dark theme" src="docs/assets/shell_dark.png" />

*(demo sounds better in `.wav` but GitHub doesn't support that so it's kinda bad)*

https://github.com/user-attachments/assets/c75e7141-5d73-40f4-b182-d4f5bc49ad1e

## Features

-   **Transcript first.** Type, paste or import `.txt`, `.pdf`, `.epub` or subtitles. Each run of
    text belongs to a character, and only the clips whose text or voice changed need generating
    again.
-   **Timeline and mixer.** One track per character, with mute, solo, fader, pan, automation,
    fades, markers, loops and timecode.
-   **Two engines.** Kokoro's named and mixable voices in 8 languages, and Audio8, which clones a
    voice from a short recording. Each character picks its own.
-   **Audio8 GPU rendering.** Use local CUDA or send Audio8 synthesis to your private Hugging Face
    dedicated GPU Space. Choose the render location under Settings > Performance.
-   **Non-destructive FX.** A Pedalboard chain (compressor, EQ, reverb, convolution reverb, delay
    and more) applied on playback and export, per project, character or clip.
-   **Dubbing.** Subtitle import, fit-to-slot timing, the original dialogue and a reference video
    to play against.
-   **Recordings and music.** Edit a recording by editing its transcript, and add music beds that
    duck under speech.
-   **Export.** One file in wav, mp3, flac or ogg, with `.srt` subtitles and a cue sheet.
-   **One-file projects.** A `.tbaw` holds the text, the audio and every voice it uses, so it opens
    on another machine.

## What's new

In 4.0.0-beta.2:

-   Subtitle import, Fit to slot, the original dialogue and a reference video, for dubbing
-   A mixer: mute, solo, faders, pan, automation, fades and crossfades, in stereo
-   Takes, pauses between clips, and ripple when a regenerated clip changes length
-   A character library shared by every project, and an engine choice per character
-   Subprojects, so a book can be one project per chapter
-   Music beds with ducking, and editing a recording as text
-   Convolution reverb, markers, loops, timecode and word-by-word highlighting
-   Whisper as the default transcriber, and text split at sentence ends near a word count
-   An Engine row in Settings, a Voices tab for any engine, and each engine's own language and
    model settings
-   Kokoro optional: a project whose engine isn't installed opens and plays, and engines can be
    plugins
-   Transcript details (Options menu): segment boundaries, lexicon rewrites, gaps, and each clip's
    length and status
-   Typing, scrolling and timeline updates stay fast in long projects, plus Options > Force refresh
-   A clip made from a `[Speaker:FX]:` line no longer reads the tag aloud, and the tag's FX is
    applied to the clip
-   On Windows, an impulse response name with a colon is refused instead of loading a different file
-   Options > Settings... holds the program and project settings in an OBS-style window; the
    Settings tab keeps only the voice
-   An FX change in a long project renders in the background instead of freezing the window, and
    undoing a character change or a text replace copies only what the edit touched

The [changes page](docs/changes.html) has the full detail for every version, including what the
update does to existing projects.

## Windows installer

Download the Windows 11 x64 MSI from the newest prerelease and compare its
SHA-256 with the attached checksum. The beta is unsigned. The MSI provides the
desktop runtime, and **Finish** opens setup for an optional private Hugging
Face Gradio dedicated GPU Space. You can choose **Skip for now** or return via
**Options → Hugging Face Space**.

Choose Local for your own GPU or CPU, or connect a private Hugging Face Space
using [Nvidia T4](deploy/space/README.md) or [ZeroGPU](deploy/zerogpu/README.md).

New installations store app data under `%LOCALAPPDATA%\KokoroHF`. Upgrades
from 4.0.1 pick up the existing profile, saved credentials, and renderer.
The older 4.0.2 MSI installed program files under
`%LOCALAPPDATA%\Programs\KokoroHF`. The Program Files installer starts with 4.0.3.

### Enable local NVIDIA CUDA

The MSI includes a CPU runtime for offline installation. On a machine with a
compatible NVIDIA driver, the optional setup downloads a hash-verified CUDA
12.8 PyTorch runtime to your Windows profile. Close KokoroHF, then run:

```powershell
$app = Join-Path $env:ProgramFiles 'KokoroHF'
& "$app\runtime\python.exe" -E -s -B "$app\app\scripts\install_cuda.py"
```

Setup checks CUDA on your GPU before enabling the runtime. Reopen KokoroHF
and choose **Options → Device → CUDA** for local rendering.

## Install from source

You need Python 3.11+ and [eSpeak NG](https://github.com/espeak-ng/espeak-ng).

```bash
git clone --depth 1 https://github.com/asparks1987/KokoroHF.git
cd KokoroHF
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

Install matching PyTorch and TorchAudio wheels from
[pytorch.org](https://pytorch.org/get-started/locally/) for your OS and GPU.

Kokoro is optional. Without the `kokoro` package (and eSpeak NG) the app
runs Audio8 and the test engine, and a Kokoro project opens and plays but doesn't generate.

Models download from Hugging Face the first time you use them. Whisper, the transcriber, is about
1.6 GB and the app asks first. For a smaller one, copy `.env.example` to `.env` and set
`WHISPER_MODEL` to `small`, `base` or `tiny`. `VOSK_MODEL_PATH` there switches on the offline
Vosk engine.

Looking for 3.2.0, the old one-text-box app? It's frozen. Clone the `3.2.0` tag with `--branch 3.2.0` and follow
the README in that checkout. Only `presets/` and `custom_voices/` carry over between the two.

## Build the MSI

Use Windows x64, PowerShell 7.2+, the .NET SDK and the Visual Studio C++ Build
Tools with the x64 redistributable files. From the repository root run:

```powershell
.\build-msi.ps1 -Version 0.0.0
```

The installer and checksum appear in `dist\installer`. The script downloads
the pinned, hash-verified Python runtime and Windows wheels and runs an
offline runtime smoke test before packaging. The built MSI installs for all
users under `%ProgramFiles%\KokoroHF`, creates desktop and Start menu
shortcuts, and registers an uninstaller under **Settings → Apps → Installed
apps**. Installation and removal require administrator approval. The
installer leaves per-user projects and profiles in place. When moving from
the 4.0.2 per-user MSI, uninstall that version before installing this build.

To test installation and removal, run `scripts\test-msi.ps1` from an elevated
PowerShell session on a clean Windows machine. Pass `-SigningThumbprint` to
the builder when you have an Authenticode certificate and SignTool.

## Release a version

Commit and push to `main` normally. Source runs report `development`. Preview
installer builds in GitHub Actions default to version `0.0.0` and stay as
workflow artifacts.

To ship, tag the exact reviewed commit on `main` with an unused version higher
than the current release. For example, from that commit run:

```powershell
git tag v4.0.3
git push origin v4.0.3
```

GitHub Actions builds and tests the MSI from that commit, stamps the tag version
into the installer and app, then publishes an unsigned prerelease with its
checksum and generated notes. Pages updates its download links from the newest
published release with both assets. Request one release at a time. If publishing
fails after the build succeeds, use **Re-run failed jobs** to resume with the
same installer files.

## Usage

When you connect a private KokoroHF Space or start a cloud render, the app
checks for bundled worker updates. A Hugging Face token with write access
lets it install updates and wait for the Space to restart automatically.

Choose **Workspace > Arrangement** for a full-width timeline, a compact
playback and generation bar above it, and the transcript and editing tabs
below. Pair it with **Options > Theme > Studio** for the slate and teal
palette. KokoroHF remembers your layout separately for each workspace.

Run `python main.py`, or double-click `run.bat` on Windows.

1.  Pick a recent project from the welcome dialog, or start a new one.
2.  Type or import text, select a range and choose a character. Or type `[Marta]:` at the start
    of a line, and Generate > Auto-split turns a tagged transcript into clips.
3.  Press Generate. Only stale clips generate.
4.  Press Space to play. Drag clips on the timeline to move them.
5.  File > Export writes the audio file. File > Save writes the `.tbaw`.

The [docs site](docs/index.html) covers the workflows, every setting, tags and the `.tbaw`
format.

## Tests

```bash
pip install -r requirements-test.txt
pytest                                     # fast suite, mocked, no model needed
pytest -m integration tests/integration -s # real generation, needs eSpeak NG
```

CI runs the fast suite on Windows and Ubuntu, without the Qt widget tests. Those run locally,
headless. The integration tests write each sample next to a transcript under `tests/output/` for
you to listen to.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Security reports go through the repository's Security tab,
not Issues ([SECURITY.md](SECURITY.md)).

## Built with

[Kokoro](https://github.com/hexgrad/kokoro),
[Audio8-TTS](https://huggingface.co/Audio8/Audio8-TTS-Preview-0.6b),
[Pedalboard](https://github.com/spotify/pedalboard),
[PySide6](https://doc.qt.io/qtforpython/), PyTorch, SoundFile and sounddevice, PyPDF and
EbookLib.
