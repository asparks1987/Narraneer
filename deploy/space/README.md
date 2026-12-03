---
title: Narraneer Render
sdk: gradio
sdk_version: 5.49.1
python_version: 3.12.12
app_file: app.py
---

Dedicated GPU worker and audiobook studio for Narraneer. The browser accepts a
reference WAV, its transcript, and chapter text, with controls for batch size,
token limit, sampling, and fast CUDA matrix operations. Chapter output is a
downloadable 44.1 kHz WAV.
Use a voice reference of 30 seconds or less with the transcript of that recording.

## Deploy on Hugging Face

1. To keep your ZeroGPU Space available, create a separate private Gradio Space
   for T4. If converting an existing Space, keep its visibility and secrets.
   Upload the five files in this directory to the Space repository root.
   The desktop connection requires a private Space.
2. In **Settings > Space hardware**, select the tier you want. The desktop
   checks the running worker protocol and batch limit for that Space.
   The worker uses one CUDA device per process on multi-GPU tiers.
3. In runtime logs, check for CUDA, the selected device name, and `Audio8 ready.`
4. In the desktop editor, open **Options > Hugging Face Space** and reconnect.
   Render a short clip and a chapter with multiple paragraphs.

Gradio runs one generation at a time. The browser writes each chunk to temporary
disk and stitches chunks in order. Download the chapter before restarting the
Space. Gradio expires cached uploads and downloads after 30 minutes.

## Update an existing Space

This directory is an independently deployable Gradio subproject. Its
`requirements.txt`, `packages.txt`, and `app.py` are the Space build inputs.
Desktop setup uploads a worker only when provisioning a new empty Space.
Connecting and rendering check the API without publishing changes.

After signing in with a token that can read the existing Space, download its
source into a separate directory so you can compare it with this template:

```powershell
hf download asparks3410/Narraneer --repo-type=space --local-dir spaces/narraneer
```

Develop and review changes in the Space subproject. Publish a reviewed Space
build explicitly from that directory when you want Hugging Face to rebuild it:

```powershell
hf upload asparks3410/Narraneer . . --repo-type=space --exclude ".cache/**" ".env" ".env.*"
```

## Desktop batch size

The dedicated worker and browser page default to 128 segments per request. The
desktop Audio8 Space Batch Size also defaults to 128. To tune
that limit for the selected hardware, add the Space variable
`NARRANEER_MAX_BATCH` in **Settings > Variables and secrets** (for example,
`256`). The dedicated worker accepts values from 1 to 512. After the Space
restarts, set **Space Batch Size** in the desktop Audio8 settings. The desktop
uses the lower of its setting and the limit advertised by the Space. ZeroGPU
keeps its separate worker limit of 16.

GPU memory use depends on the batch size, segment lengths, voice reference,
and Max New Tokens. If a batch runs out of memory, the worker automatically
splits it and retains the segment order. A single segment can still exceed
available VRAM; shorten it or choose a larger GPU tier. Fast CUDA matrix
operations can be disabled for full float32 matrix precision.
