# Narraneer release checklist

This checklist separates repeatable repository checks from validation that must
be performed on a real Windows machine with the target audio hardware.

## Automated checks

Run from the repository root:

```powershell
python -m compileall -q kokoro_hf scripts
python main.py --self-test
pytest -q
git diff --check
```

The self-test runs offline and verifies the installed-runtime Qt/audio startup
path, dependency imports, basic file handling, and clean shutdown. The full
suite covers the deterministic practice book, local rendering contracts,
project migration, export validation, Hugging Face retry behavior, and Qt
dialogs.

## Hugging Face connectivity

In Narraneer, open **Options → Hugging Face Space → Test connection**. Confirm
that the dialog reports the expected account, private Space, Gradio SDK, runtime
stage, and hardware. The check is read-only and uses Narraneer's IPv4-only HTTPS
transport. A `401 Unauthorized` response from an unauthenticated diagnostic
request is expected; it proves the Hub endpoint is reachable, not that a token
is valid.

## Windows release machine

1. Build the MSI with `build-msi.ps1` and verify its SHA-256 sidecar.
2. Run `scripts/test-msi.ps1` from an elevated PowerShell session on a clean
   Windows 11 x64 machine. Confirm install, desktop and Start Menu shortcuts,
   repair, launch, and uninstall.
3. If an NVIDIA GPU is present, use **Options → Set up NVIDIA GPU**, accept the
   displayed NVIDIA terms, select **CUDA** under **Options → Device**, and run
   a short local Audio8 render. Confirm that the device is CUDA rather than CPU
   and that VRAM is released after the worker exits.
4. With a real microphone, record a reference, review its transcript and quality
   warnings, audition the clone, repair one generated sentence, and undo the
   repair.

## Encoded delivery

Install FFmpeg so both `ffmpeg` and `ffprobe` are on `PATH`, then export a short
M4B with chapter metadata and optional artwork. Open it in an independent
player (for example VLC, Apple Books, or another M4B-capable player) and verify
chapter navigation, duration, audio content, artwork, and spoken credits. The
export dialog uses FFprobe when available to validate the written container;
the repository's deterministic delivery tests remain runnable without FFmpeg.

## First-user observation

Give a new user an EPUB and a microphone. Observe whether they can complete the
guided voice setup, understand a failed or waking Space from the status text,
resume an interrupted render, find the review inbox, and play the exported
chapter without assistance. Record any point where they need undocumented help
and convert it into a documentation or UI issue before publishing the release.
