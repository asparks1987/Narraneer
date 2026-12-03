---
title: Narraneer Render
sdk: gradio
sdk_version: 5.49.1
python_version: 3.12.12
app_file: app.py
---

Private ZeroGPU render worker for the Narraneer desktop editor. It renders
English Kokoro clips at 24 kHz and Audio8 voice-cloned clips at 44.1 kHz.

The desktop checks the running API when connecting or rendering. Deploy changes
to this ZeroGPU worker separately when ready to rebuild the Space.
