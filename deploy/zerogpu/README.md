---
title: KokoroHF Render
sdk: gradio
sdk_version: 5.49.1
python_version: 3.12.12
app_file: app.py
---

Private ZeroGPU render worker for the KokoroHF desktop editor. It renders
English Kokoro clips at 24 kHz and Audio8 voice-cloned clips at 44.1 kHz.

KokoroHF checks for worker updates when connecting or starting a cloud render.
Automatic updates require a Hugging Face token with write access to the Space.
