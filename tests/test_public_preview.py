import base64
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from threading import Event

import numpy as np
import pytest
import soundfile as sf

TestClient = pytest.importorskip("fastapi.testclient").TestClient

from deploy.public.app import create_app


def test_public_preview_keeps_voice_and_result_request_local():
    wav = BytesIO()
    sf.write(wav, np.zeros(800, dtype=np.float32), 8000, format="WAV")
    source = wav.getvalue()
    calls = []

    def renderer(path, transcript, text):
        reference = Path(path)
        assert reference.read_bytes() == source
        calls.append((reference, transcript, text))
        return source

    payload = {"voice": "upload", "reference": base64.b64encode(source).decode(),
               "transcript": "Reference words.", "text": "Preview text.", "permission": True}
    with TestClient(create_app(lambda: renderer)) as first:
        assert first.get("/").status_code == 200
        assert first.post("/preview", json={**payload, "permission": False}).status_code == 400
        assert first.post("/preview", json={**payload, "text": "x" * 401}).status_code == 400
        assert first.post("/preview", json={**payload, "reference": "YmFk"}).status_code == 400
        result = first.post("/preview", json=payload)
        assert result.status_code == 200
        assert result.headers["cache-control"] == "no-store"
        assert result.content == source
        assert first.get("/gradio_api/file=reference.wav").status_code == 404

    [(path, transcript, text)] = calls
    assert (transcript, text) == ("Reference words.", "Preview text.")
    assert not path.exists()


def test_public_preview_rejects_requests_when_queue_is_full(monkeypatch):
    from deploy.public import app as preview_module

    monkeypatch.setattr(preview_module, "MAX_VISITORS", 1)
    monkeypatch.setattr(preview_module.subprocess, "run", lambda *args, **kwargs: None)
    rendering = Event()
    release = Event()

    def renderer(path, transcript, text):
        rendering.set()
        if not release.wait(5):
            raise RuntimeError("Test did not release the renderer")
        return b"test audio"

    payload = {"voice": "sample-one", "text": "Preview text."}
    with TestClient(create_app(lambda: renderer)) as client, ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(client.post, "/preview", json=payload)
        try:
            assert rendering.wait(5)
            blocked = client.post("/preview", json=payload)
            assert blocked.status_code == 429
            assert blocked.headers["retry-after"] == "15"
        finally:
            release.set()
        assert first.result(timeout=5).status_code == 200
