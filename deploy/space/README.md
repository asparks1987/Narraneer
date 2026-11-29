---
title: KokoroHF Render
sdk: gradio
sdk_version: 5.49.1
python_version: 3.12.12
app_file: app.py
---

Dedicated GPU worker for KokoroHF. The browser also accepts a reference WAV,
its transcript, and chapter text. Chapter output is a downloadable 44.1 kHz WAV.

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

KokoroHF checks the Space when connecting or starting a cloud render. If the
bundled worker differs, the app uploads the changed runtime files and waits
for Hugging Face to restart the Space before sending audio or text. Updates
require a Hugging Face token with write access to the Space.

## Desktop batch size

The dedicated worker accepts 16 segments per request by default. To raise
that limit, add the Space variable `KOKOROHF_MAX_BATCH` in **Settings >
Variables and secrets** (for example, `32`). The worker accepts values from
1 to 128. After the Space restarts, set **Space Batch Size** in the desktop
Audio8 settings. The desktop uses the lower of its setting and the limit
advertised by the Space. ZeroGPU keeps its separate worker limit of 16.

GPU memory use depends on the batch size, segment lengths, voice reference,
and Max New Tokens. If a request runs out of GPU memory, lower Space Batch
Size and retry. Keep the same model and sampling settings.
