"""Dispatch cached Audio8 clip work across independent render targets."""
from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import multiprocessing
import time
import numpy as np

from kokoro_hf.engines import hf_credentials, hf_setup
from kokoro_hf.engines.audio8_hf import (
    Audio8BatchRun, Audio8SpaceRun, DEFAULT_SPACE_BATCH, MAX_SPACE_BATCH, MODEL_REVISION,
)


def validate_audio(audio):
    if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
        raise RuntimeError("Audio8 returned invalid audio.")
    frame_size = 2048
    frames = len(audio) // frame_size
    if frames < 20:
        return
    blocks = audio[:frames * frame_size].reshape(frames, frame_size)
    power = abs(np.fft.rfft(blocks * np.hanning(frame_size), axis=1)) ** 2
    total_power = np.maximum(power.sum(axis=1), 1e-12)
    loud = np.mean(blocks ** 2, axis=1) > 1e-5
    window = np.ones(20)
    # Match the standalone Space worker's checks before caching audio.
    for cutoff, fraction, count in ((7950, 0.10, 10), (5000, 0.30, 14)):
        start = int(np.ceil(cutoff * frame_size / 44100))
        band = power[:, start:].sum(axis=1) / total_power
        if np.any(np.convolve(loud & (band > fraction), window, mode="valid") >= count):
            raise RuntimeError("Audio8 returned a sustained noise burst. Regenerate the affected clip.")


def _local_worker(connection, device):
    import torch
    from kokoro_hf.engines import audio8_tts
    from kokoro_hf.engines.audio8_tts import Audio8Engine, _local_render

    torch.cuda.set_device(device)
    torch.backends.cudnn.allow_tf32 = False
    audio8_tts._model_revision = MODEL_REVISION
    engine = Audio8Engine()
    engine.local_device = device
    # References are encoded on this worker. Avoid concurrent writes to the
    # desktop's shared reference-code cache.
    engine.cache_reference_codes = False
    references = OrderedDict()

    def generate(texts, voice, transcript, timings, sizes):
        out_of_memory = False
        try:
            audio = engine.generate_segments_batch(
                texts, voice, transcript, 1.0, "English", require_finished=True,
                reference_cache=references, timings=timings,
            )
        except torch.cuda.OutOfMemoryError:
            out_of_memory = True
            error = "Audio8 GPU ran out of memory for one segment."
        except RuntimeError as exc:
            if "reached the token limit" not in str(exc):
                raise
            error = str(exc)
        else:
            sizes.append(len(texts))
            return audio
        if out_of_memory:
            torch.cuda.empty_cache()
        if len(texts) == 1:
            return [RuntimeError(error)]
        midpoint = len(texts) // 2
        return (generate(texts[:midpoint], voice, transcript, timings, sizes)
                + generate(texts[midpoint:], voice, transcript, timings, sizes))

    try:
        with _local_render():
            while True:
                try:
                    texts, voice, transcript, options = connection.recv()
                except EOFError:
                    break
                try:
                    for key, value in options.items():
                        setattr(engine, key, value)
                    timings = dict.fromkeys(("model", "prepare", "generate", "decode"), 0.0)
                    sizes = []
                    audio = generate(texts, voice, transcript, timings, sizes)
                    connection.send((True, (audio, timings, sizes)))
                except Exception as error:
                    connection.send((False, str(error)))
    finally:
        engine.worker.stop()
        connection.close()


class LocalRenderRun(Audio8BatchRun):
    def __init__(self, device, cancel, batch_size, on_status=None):
        super().__init__(cancel, batch_size, "audio8-cuda")
        self.device = device
        self.clip_window = batch_size * 2
        self.on_status = on_status
        ctx = multiprocessing.get_context("spawn")
        self.connection, self.child = ctx.Pipe()
        self.process = ctx.Process(target=_local_worker, args=(self.child, device), daemon=True)

    def __enter__(self):
        try:
            self.process.start()
        except Exception:
            self._executor.shutdown(wait=True)
            self.connection.close()
            raise
        finally:
            self.child.close()
        return self

    def __exit__(self, *_):
        self._executor.shutdown(wait=True)
        self.connection.close()
        self.process.join(timeout=1)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()
        self.process.close()

    def _select_batch(self, compatible):
        anchor_length = len(compatible[0].text)
        return sorted(compatible, key=lambda item: abs(len(item.text) - anchor_length))[:self.batch_size]

    def _render_batch(self, batch):
        first = batch[0]
        start = time.monotonic()
        self.connection.send(([item.text for item in batch], first.voice, first.transcript, first.options))
        deadline = start + 180
        while not self.connection.poll(0.2):
            self._check_cancel()
            if not self.process.is_alive():
                raise RuntimeError(f"Audio8 worker on {self.device} stopped.")
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Audio8 worker on {self.device} timed out.")
        success, result = self.connection.recv()
        if not success:
            raise RuntimeError(result)
        audio, timings, sizes = result
        if self.on_status and sizes:
            overhead = max(0, time.monotonic() - start - sum(timings.values()))
            self.on_status(
                f"{self.device} · GPU batch {'+'.join(map(str, sizes))} · "
                f"model {timings['model']:.1f}s · prep {timings['prepare']:.1f}s · "
                f"generate {timings['generate']:.1f}s · decode {timings['decode']:.1f}s · "
                f"IPC/other {overhead:.1f}s", False,
            )
        return audio


@contextmanager
def _space_worker(repo, wake, cancel, batch_size, status):
    from huggingface_hub import HfApi

    token = hf_credentials.get_token()
    if not token:
        raise RuntimeError("Connect your Hugging Face account before using the GPU pool.")
    api = HfApi(endpoint=hf_setup.HUB, token=token)
    owner = api.whoami()["name"]
    if "/" not in repo:
        repo = f"{owner}/{repo}"
    if repo.count("/") != 1 or repo.split("/")[0].casefold() != owner.casefold():
        raise RuntimeError("Pool Spaces must be in your signed-in Hugging Face account.")
    hf_setup._validated_name(repo.split("/")[1])
    info = api.space_info(repo, timeout=15)
    if not info.private or info.sdk != "gradio":
        raise RuntimeError("The pool requires a private Gradio Space.")
    runtime = info.runtime or api.get_space_runtime(repo)
    previous = runtime.stage
    started = False
    try:
        if previous in {"PAUSED", "SLEEPING", "STOPPED"}:
            if not wake or cancel.is_set():
                raise RuntimeError(f"{repo} is {previous.lower()} and automatic wake is disabled.")
            api.restart_space(repo)
            started = True
        deadline = time.monotonic() + 300
        while runtime.stage not in {"RUNNING", "RUNNING_BUILDING"}:
            if runtime.stage in {"BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR"}:
                raise RuntimeError(f"{repo} reported {runtime.stage}.")
            if time.monotonic() >= deadline or cancel.wait(3):
                raise RuntimeError(f"Stopped waiting for {repo}.")
            runtime = api.get_space_runtime(repo)
        with Audio8SpaceRun(cancel, batch_size, status, token=token, repo=repo) as run:
            run._connect()
            yield run
    finally:
        if started and previous == "PAUSED":
            api.pause_space(repo)


def _outcome(clip_id, error, cancelled):
    return {"clip_id": clip_id, "success": False, "results": [], "error": error, "cancelled": cancelled}


async def schedule(clips, workers, render, cancel, pause, progress=None, status=None, *, local_count=0):
    """Ready workers draw batches. Accept completed clips once and preserve input order."""
    pending = deque(range(len(clips)))
    outcomes = [None] * len(clips)
    errors = {}
    active = 0
    local_ready = [asyncio.Event() for _ in range(local_count)]

    def finish(index, outcome):
        outcomes[index] = outcome
        if progress:
            progress(clips[index][0], outcome["success"])

    async def work(worker_index, label, factory, capacity):
        nonlocal active
        indices = []
        stack = ExitStack()
        try:
            run = await asyncio.to_thread(stack.enter_context, factory())
            if worker_index >= local_count:
                for ready in local_ready:
                    await ready.wait()
            throughput = None
            while (pending or active) and not cancel.is_set():
                if pause.is_set() or not pending:
                    await asyncio.sleep(0.05)
                    continue
                limit = min(int(getattr(run, "clip_window", run.batch_size)), capacity)
                count = limit
                if throughput is None and worker_index < local_count:
                    count = min(count, run.batch_size)
                indices = [pending.popleft() for _ in range(min(count, len(pending)))]
                if worker_index < local_count:
                    local_ready[worker_index].set()
                jobs = [clips[i] for i in indices]
                start = time.monotonic()
                active += 1
                try:
                    results = await render(jobs, run)
                finally:
                    active -= 1
                if len(results) != len(indices):
                    raise RuntimeError("Renderer returned the wrong number of clip outcomes.")
                retry = []
                for index, item in zip(indices, results, strict=True):
                    if item["success"] or cancel.is_set():
                        finish(index, item)
                    else:
                        errors[index] = item["error"]
                        retry.append(index)
                indices = retry
                if retry:
                    raise RuntimeError(errors[retry[0]])
                measured = len(jobs) / max(0.01, time.monotonic() - start)
                throughput = measured if throughput is None else 0.6 * throughput + 0.4 * measured
                if status:
                    status(f"{label} · {throughput:.2f} clips/s", False)
        except Exception as error:
            for index in indices:
                if outcomes[index] is None:
                    errors[index] = str(error)
                    pending.append(index)
            if status:
                status(f"{label} unavailable: {error}", False)
            return str(error)
        finally:
            if worker_index < local_count:
                local_ready[worker_index].set()
            try:
                await asyncio.to_thread(stack.close)
            except Exception:
                if status:
                    status(f"{label}: could not restore the worker's previous state.", False)

    worker_errors = await asyncio.gather(*(work(index, *worker) for index, worker in enumerate(workers)))
    unavailable = next((error for error in worker_errors if error), "No eligible GPU pool workers.")
    for index, outcome in enumerate(outcomes):
        if outcome is None:
            finish(index, _outcome(clips[index][0], "Render cancelled." if cancel.is_set()
                                   else errors.get(index, unavailable), cancel.is_set()))
    return outcomes


async def render_pool(engine, clips, render_group, progress):
    import torch
    from kokoro_hf.engines.audio8_tts import _automatic_gpu_batch_size

    config = clips[0][2]
    requested = max(1, min(MAX_SPACE_BATCH, int(config.get("space_batch_size", DEFAULT_SPACE_BATCH))))
    def configured(key):
        return [item.strip() for item in (config.get(key) or "").split(",") if item.strip()]

    wake = {name.casefold() for name in configured("pool_wake_spaces")}
    workers = []
    for index in range(torch.cuda.device_count() if config.get("pool_local_gpus", True) else 0):
        device = f"cuda:{index}"
        batch = max(1, min(8, int(config.get("gpu_batch_size") or _automatic_gpu_batch_size(device))))
        workers.append((device, lambda d=device, b=batch: LocalRenderRun(
            d, engine.cancel_event, b, engine.on_status), batch * 2))
    local_count = len(workers)
    if not local_count and config.get("pool_local_gpus", True) and engine.on_status:
        engine.on_status("GPU Pool: no local CUDA devices detected. Check NVIDIA GPU setup.", False)
    spaces = dict.fromkeys(name.casefold() for name in configured("pool_spaces"))
    for repo in spaces:
        can_wake = repo in wake
        workers.append((repo, lambda r=repo, w=can_wake: _space_worker(
            r, w, engine.cancel_event, requested, engine.on_status), requested))

    async def render(jobs, run):
        threads = min(len(jobs), int(getattr(run, "clip_window", run.batch_size)))
        with ThreadPoolExecutor(max_workers=threads, thread_name_prefix="audio8-pool") as executor:
            return await render_group([
                (cid, text, {**cfg, "_audio8_space_run": run, "_clip_executor": executor,
                             "num_threads": threads}) for cid, text, cfg in jobs
            ])

    return await schedule(clips, workers, render, engine.cancel_event, engine.pause_event,
                          progress, engine.on_status, local_count=local_count)
