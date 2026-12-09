# Narraneer

Narraneer is an open-source audiobook studio focused on Audio8 voice cloning. Import an EPUB, PDF, or script, assign each character a saved voice reference, edit the narration on a timeline, and export a finished audiobook.

[Download Narraneer for Windows](https://github.com/asparks1987/Narraneer/releases) · [Installation guide](https://asparks1987.github.io/Narraneer/install.html) · [Settings reference](https://asparks1987.github.io/Narraneer/settings.html) · [Hugging Face Space](https://huggingface.co/spaces/asparks3410/Narraneer)

## Quick start

1. Install the latest Windows x64 release.
2. Import an EPUB, PDF, or text script and begin with one chapter.
3. Open **Voices**, optionally use **Trim…** or the previewable **Clean up…** tool to prepare a clear reference, then save it and enter the exact transcript spoken in that recording. The original recording is preserved. Use only voices you own or have permission to clone. Cloud references must be 30 seconds or shorter.
4. Create or select a character, choose **Audio8 TTS**, and assign the saved reference.
5. Preview a few lines, adjust the Audio8 sampling settings if needed, then generate the remaining clips.
6. Use **File → Export** to create WAV, MP3, FLAC, Ogg, or chaptered M4B audio. M4B export requires FFmpeg on PATH.

Want to explore the interface first? Choose **File → Welcome… → Open offline practice book**. Narraneer creates a small original manuscript and deterministic Dummy-engine test audio locally, without downloading a model or connecting to Hugging Face.

Long clip batches are resumable: if Narraneer closes or a render fails, reopen the project and it will offer to resume matching unfinished clips without repeating completed audio.

Voice references can be moved between Narraneer profiles with **Voices → Export bundle…** and **Import bundle…**. Bundles contain only the WAV, transcript, and an integrity manifest; they never include Hugging Face tokens or project credentials.

When an Audio8 reference is replaced, Narraneer preserves its prior WAV and transcript as a stable version. In **Edit → Characters…**, choose a saved voice version to pin the book to that recording; leave **(current)** selected to follow future replacements.

## Rendering options

### Local CPU or NVIDIA CUDA

Narraneer includes the CPU runtime. On Windows, choose **Options → Set up NVIDIA GPU** from the installed app or a `run.bat` launch. Review the NVIDIA terms and accept the download. Restart Narraneer after setup, then choose **CUDA** under **Options → Device** and choose **Local** as Audio8’s render location.

If CUDA is unavailable, Narraneer continues to work on CPU. The application does not bundle NVIDIA’s runtime by default because it is hardware- and license-dependent.

### Private Hugging Face Space

For faster rendering, connect a private Gradio Space under **Options → Hugging Face Space**. A Hugging Face token with permission to create or update Spaces is required when provisioning a new one. Cloud rendering sends the selected text, reference WAV, and reference transcript to that Space.

The bundled Space application is in [`deploy/space`](deploy/space/README.md). New Space setup defaults to the paid NVIDIA T4 Small tier. The dedicated worker accepts 128 segments per request by default and supports up to 512 when configured:

```text
Settings → Variables and secrets → NARRANEER_MAX_BATCH=256
```

**Space Batch Size** defaults to 16 in the desktop and 128 in the dedicated browser studio. The desktop uses the lower of its setting and the advertised Space limit. The dedicated worker splits batches when VRAM is full and retries segments where it detects sustained high-frequency noise. ZeroGPU keeps its separate 16-segment limit.

For timeline batch rendering, open **Options → Settings → Performance** and
select **GPU Pool (clip batches)** for Audio8. Enable local CUDA GPUs and enter
comma-separated private Space IDs such as `your-account/book-render`. A Space
must be listed in both **Private Spaces** and **Automatically Wake** for the
pool to start it. Waking a paid Space may incur charges. Narraneer distributes
unfinished clips among ready workers and retains the timeline order.

The desktop no longer silently overwrites an existing Space during normal connection or rendering. Update the Space deliberately from the `deploy/space` subproject when you want to publish a reviewed worker change.

Narraneer applies an IPv4-first policy to Hugging Face and Gradio connections and retries transient DNS, connection, timeout, and server errors with backoff. Hugging Face model downloads use the normal HTTPS Hub transport instead of the optional Xet transfer path, which avoids a common source of intermittent connectivity failures on Windows networks. A failed cloud job is reported only after the retry window is exhausted; it can still be cancelled from the progress panel.

### Public browser preview

The [public preview source](deploy/public/README.md) offers short voice-cloning previews with a sample voice or an uploaded WAV and matching transcript. Visitors can play or download the result without an account or token. The preview runs in its own public Space on a dedicated GPU.

## Run from source

On Windows, install Python 3.12 x64 with the `py` launcher, then run `run.bat`. The first run creates a virtual environment and installs the dependencies, including CPU PyTorch. Each launch runs your current source files directly, so you can close and relaunch after editing without rebuilding the MSI.

The test environment lives in `%LOCALAPPDATA%\NarraneerDev`. **Options → Set up NVIDIA GPU** downloads CUDA into the test environment’s `venv` folder. Delete that folder to rebuild the dependencies on the next launch while keeping your test settings and voices. Delete the whole `NarraneerDev` folder to also reset its test profile and caches. Save any test projects you want to keep outside that folder.

For manual setup, use Python 3.12. Install PyTorch and torchaudio for your platform and GPU using the [PyTorch installation guide](https://pytorch.org/get-started/locally/), then run:

```powershell
python -m pip install -r requirements.txt
python main.py
```

The legacy Kokoro engine is optional and has separate dependencies:

```powershell
python -m pip install -r requirements-legacy.txt
```

Narraneer projects, saved voices, settings, and existing connected Spaces remain compatible with the former KokoroHF application where the corresponding engine is installed.

## Development roadmap

See the [audiobook production roadmap](docs/AUDIOBOOK_ROADMAP.md) for all 50 improvements, current progress, and acceptance checks.

## Build and release

The Windows installer is built manually with PowerShell 7 on Windows 11 x64:

```powershell
./build-msi.ps1 -Version 0.0.1
```

Normal commits and pushes do not require changing the application version. The GitHub Actions release workflow builds and publishes the MSI when a new unused `vMAJOR.MINOR.PATCH` tag is pushed to `main`, and generates the release notes and SHA-256 checksum. See [CONTRIBUTING.md](CONTRIBUTING.md) for the release process.

## Privacy and licensing

Narraneer’s application source is licensed under [Apache-2.0](LICENSE). Local rendering stays on your computer. Hugging Face rendering sends the text and voice-reference data required for the requested job to your selected private Space; review your Space visibility and Hugging Face terms before use.

Bundled and optionally downloaded dependencies retain their own licenses. See [packaging/windows/THIRD-PARTY.md](packaging/windows/THIRD-PARTY.md) for notices and component-specific terms.

Narraneer is not affiliated with the Audio8 model authors, Hugging Face, or the original KokoroGUI project.
