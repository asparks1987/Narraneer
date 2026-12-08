import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace
import threading
import time

import numpy as np
import pytest

from kokoro_hf.engines.audio8_pool import LocalRenderRun, schedule, validate_audio


def test_local_worker_coalesces_compatible_segments_and_routes_results(monkeypatch):
    worker = LocalRenderRun("cuda:0", threading.Event(), batch_size=4)
    calls = []

    def render(batch):
        calls.append([(item.text, item.options["top_k"]) for item in batch])
        return [item.text for item in batch]

    monkeypatch.setattr(worker, "_render_batch", render)
    requests = [("a short sentence", 50), ("b", 50), ("close in length", 50),
                ("another line", 50), ("different sampling", 10)]
    barrier = threading.Barrier(len(requests))

    def submit(request):
        text, top_k = request
        barrier.wait(timeout=5)
        return list(worker.render([text], "voice.wav", "reference words", {"top_k": top_k}))

    try:
        with ThreadPoolExecutor(max_workers=len(requests)) as executor:
            assert list(executor.map(submit, requests)) == [[text] for text, _ in requests]
    finally:
        worker._executor.shutdown(wait=True)
        worker.connection.close()
        worker.child.close()
        worker.process.close()
    assert sorted(len(batch) for batch in calls) == [1, 4]
    assert all(len({top_k for _, top_k in batch}) == 1 for batch in calls)


def test_local_gpu_claims_work_even_if_space_starts_first():
    async def run():
        claims = []

        def local():
            time.sleep(0.05)
            return nullcontext(SimpleNamespace(label="local", batch_size=1))

        def space():
            return nullcontext(SimpleNamespace(label="space", batch_size=32))

        async def render(jobs, worker):
            claims.append((worker.label, [job[0] for job in jobs]))
            await asyncio.sleep(0.04)
            return [{"clip_id": job[0], "success": True, "results": []} for job in jobs]

        clips = [(str(i), str(i), {}) for i in range(20)]
        outcomes = await schedule(clips, [("local", local, 1), ("space", space, 32)], render,
                                  threading.Event(), threading.Event(), local_count=1)
        assert claims[0] == ("local", ["0"])
        assert any(label == "space" for label, _ in claims)
        assert [item["clip_id"] for item in outcomes] == [str(i) for i in range(20)]

    asyncio.run(run())


def test_local_pool_uses_full_batches_after_a_slow_cold_start(monkeypatch):
    from kokoro_hf.engines import audio8_pool

    claims = []
    clock = iter((0, 60, 60, 65))
    monkeypatch.setattr(audio8_pool, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    worker = SimpleNamespace(batch_size=4, clip_window=8)

    async def render(jobs, run):
        claims.append(len(jobs))
        return [{"clip_id": job[0], "success": True, "results": []} for job in jobs]

    clips = [(str(i), str(i), {}) for i in range(12)]
    outcomes = asyncio.run(schedule(
        clips, [("local", lambda: nullcontext(worker), 8)], render,
        threading.Event(), threading.Event(), local_count=1,
    ))
    assert claims == [4, 8]
    assert all(item["success"] for item in outcomes)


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


@pytest.mark.parametrize("frequency", [6500, 10000])
def test_pool_rejects_sustained_high_band_noise(frequency):
    time = np.arange(44100) / 44100
    validate_audio(0.1 * np.sin(2 * np.pi * 500 * time))
    tone = 0.1 * np.sin(2 * np.pi * frequency * time)
    brief = tone.copy()
    brief[4410:] = 0
    validate_audio(brief)
    with pytest.raises(RuntimeError, match="noise burst"):
        validate_audio(tone)
