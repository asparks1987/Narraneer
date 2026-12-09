---
title: Narraneer Public Preview
sdk: docker
app_port: 7860
license: apache-2.0
suggested_hardware: t4-medium
---

# Narraneer public preview

Render up to 400 characters with one of two synthetic sample voices or a short WAV
reference and matching transcript. Upload only voices you have permission to use.
The Space sends WAV output directly to the browser and removes the temporary
reference file when the request ends. The browser can play or download the result.

The dedicated worker defaults to 128 segments per request. Public previews have
their own text limit and admission control, with one active GPU render and at most
two other requests admitted. The private desktop renderer supports full chapters.

## Test this checkout

From the repository root, build and run the Docker image on a machine with Docker
GPU support:

```console
docker build -f deploy/public/Dockerfile -t narraneer-public .
docker run --rm --gpus all -p 7860:7860 narraneer-public
```

Open http://localhost:7860 and try a sample voice and an authorized reference.
Use two independent browser sessions to test queue behavior and result isolation.

## Stage a Hugging Face Docker Space

Use this README and the Dockerfile at the Space repository root. Preserve the
source paths for `deploy/public/app.py`, `deploy/public/index.html`,
`deploy/space/audio8_worker.py`, and `deploy/space/requirements.txt`. Include
the root `LICENSE` and any applicable notices. The public checkpoint is
downloaded at startup without credentials. Set visibility to Public and use a
dedicated NVIDIA T4 medium. Leave Space Secrets empty and test in a signed-out
browser.

The application source is Apache-2.0 and builds on KokoroGUI by Coffee Method.
The [pinned Audio8 model and codec](https://huggingface.co/Audio8/Audio8-TTS-Preview-0.6b/tree/20e519d6e2c485ea1544f95f1fcaa6de6712bfc2)
come from upstream. The sample references are generated with the system
eSpeak NG program at request time. eSpeak NG and the container dependencies
are governed by their respective licenses.
