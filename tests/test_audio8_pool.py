import asyncio
from contextlib import nullcontext
from types import SimpleNamespace
import threading

import numpy as np
import pytest

from kokoro_hf.engines.audio8_pool import schedule, validate_audio


def test_paused_space_wakes_only_with_explicit_opt_in(monkeypatch):
    from kokoro_hf.engines import audio8_pool

    calls = []
    api = SimpleNamespace(
        whoami=lambda: {"name": "owner"},
        space_info=lambda *args, **kwargs: SimpleNamespace(
            private=True, sdk="gradio", runtime=SimpleNamespace(stage="PAUSED"),
        ),
        get_space_runtime=lambda _: SimpleNamespace(stage="RUNNING"),
        restart_space=lambda repo: calls.append(("wake", repo)),
        pause_space=lambda repo: calls.append(("pause", repo)),
    )
    monkeypatch.setattr("huggingface_hub.HfApi", lambda **kwargs: api)
    monkeypatch.setattr(audio8_pool.hf_credentials, "get_token", lambda: "test")
    monkeypatch.setattr(audio8_pool.Audio8SpaceRun, "_connect", lambda self: None)
    cancel = threading.Event()
    monkeypatch.setattr(cancel, "wait", lambda _: False)
    with pytest.raises(RuntimeError, match="automatic wake is disabled"):
        with audio8_pool._space_worker("owner/test", False, cancel, 16, None):
            pytest.fail("Paused Space was used")
    assert not calls
    with audio8_pool._space_worker("owner/test", True, cancel, 16, None) as worker:
        assert worker.batch_size == 16
    assert calls == [("wake", "owner/test"), ("pause", "owner/test")]


def test_pool_recovers_in_flight_work_after_the_queue_empties():
    async def run():
        failed_has_work = asyncio.Event()
        healthy_finished = asyncio.Event()
        clips = [(str(i), str(i), {}) for i in range(8)]
        workers = [(label, lambda label=label: nullcontext(SimpleNamespace(label=label, batch_size=4)), 4)
                   for label in ("failing", "healthy")]
        progress = []

        async def render(jobs, worker):
            if worker.label == "failing":
                failed_has_work.set()
                await asyncio.wait_for(healthy_finished.wait(), timeout=2)
                raise RuntimeError("Lost the worker")
            await asyncio.wait_for(failed_has_work.wait(), timeout=2)
            healthy_finished.set()
            return [{"clip_id": item[0], "success": True, "results": [item[1]]} for item in jobs]

        outcomes = await schedule(clips, workers, render, threading.Event(), threading.Event(),
                                  lambda cid, ok: progress.append((cid, ok)))
        assert [item["results"] for item in outcomes] == [[str(i)] for i in range(8)]
        assert sorted(progress) == [(str(i), True) for i in range(8)]

    asyncio.run(run())


def test_pool_rejects_sustained_high_band_noise():
    time = np.arange(44100) / 44100
    validate_audio(0.1 * np.sin(2 * np.pi * 500 * time))
    with pytest.raises(RuntimeError, match="noise burst"):
        validate_audio(0.1 * np.sin(2 * np.pi * 10000 * time))
