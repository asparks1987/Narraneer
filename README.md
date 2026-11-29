# Narraneer

Narraneer is an open-source audiobook studio focused on Audio8 voice cloning. Import an EPUB, PDF, or script, assign each character a saved voice reference, edit the narration on a timeline, and export a finished audiobook.

[Download Narraneer for Windows](https://github.com/asparks1987/Narraneer/releases) · [Installation guide](https://asparks1987.github.io/Narraneer/install.html) · [Settings reference](https://asparks1987.github.io/Narraneer/settings.html) · [Hugging Face Space](https://huggingface.co/spaces/asparks3410/Narraneer)

## Quick start

1. Install the latest Windows x64 release.
2. Import an EPUB, PDF, or text script and begin with one chapter.
3. Open **Voices**, save a clear WAV reference, and enter the exact transcript spoken in that recording. Use only voices you own or have permission to clone. Cloud references must be 30 seconds or shorter.
4. Create or select a character, choose **Audio8 TTS**, and assign the saved reference.
5. Preview a few lines, adjust the Audio8 sampling settings if needed, then generate the remaining clips.
6. Use **File → Export** to create WAV, MP3, FLAC, or Ogg audio.

## Rendering options

### Local CPU or NVIDIA CUDA

Narraneer includes the CPU runtime. On Windows, the installer can download the optional NVIDIA CUDA/cuDNN runtime when a compatible driver is detected. Review the NVIDIA terms and accept the download during setup, or later choose **Options → Device → Set up NVIDIA GPU**. Restart Narraneer after setup, then choose **CUDA** under **Options → Device** and choose **Local** as Audio8’s render location.

If CUDA is unavailable, Narraneer continues to work on CPU. The application does not bundle NVIDIA’s runtime by default because it is hardware- and license-dependent.

### Private Hugging Face Space

For faster rendering, connect a private Gradio Space under **Options → Hugging Face Space**. A Hugging Face token with permission to create or update Spaces is required when provisioning a new one. Cloud rendering sends the selected text, reference WAV, and reference transcript to that Space.

The bundled Space application is in [`deploy/space`](deploy/space/README.md). It runs Audio8 on the GPU tier selected in Hugging Face, including higher dedicated tiers. The dedicated worker accepts 128 segments per request by default and supports up to 512 when configured:

```text
Settings → Variables and secrets → NARRANEER_MAX_BATCH=256
```

Set **Space Batch Size** in Narraneer to the value you want; the desktop uses the lower of its setting and the limit advertised by the running Space. Larger batches use more VRAM and may need to be reduced if the selected hardware runs out of memory. ZeroGPU uses its separate 16-segment limit.

The desktop no longer silently overwrites an existing Space during normal connection or rendering. Update the Space deliberately from the `deploy/space` subproject when you want to publish a reviewed worker change.

## Run from source

Use Python 3.12. Install the PyTorch build appropriate for your operating system and GPU from the [PyTorch installation guide](https://pytorch.org/get-started/locally/), then run:

```powershell
python -m pip install -r requirements.txt
python main.py
```

The legacy Kokoro engine is optional and has separate dependencies:

```powershell
python -m pip install -r requirements-legacy.txt
```

Narraneer projects, saved voices, settings, and existing connected Spaces remain compatible with the former KokoroHF application where the corresponding engine is installed.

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
