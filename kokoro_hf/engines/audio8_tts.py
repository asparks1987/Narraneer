"""A real (non-Kokoro) second backend:
https://huggingface.co/Audio8/Audio8-TTS-Preview-0.6b - a 0.6B DualAR
zero-shot voice-cloning model. Unlike Kokoro's named/mixed `.pt` voice
embeddings, Audio8 clones a voice from a *reference WAV + a transcript of
what's said in that WAV* (`capabilities.supports_voice_cloning=True` - see
kokoro_hf/qt/docks/voice_clone_dock.py, the "Voice Reference" tab shown
only for a backend with this capability).

Follows the `dummy.py`/`kokoro.py` contract (TTSEngineBackend, base.py):
`Audio8Model` is the `SynthesisModel`, `Audio8Engine` the `EngineRunner`
around it (kokoro_hf/engine/runner.py), with the reference store, the
reference-codes cache and `generate_segment` on the engine, where the tests
patch them. Two things differ from both other backends:

1. Output is 44.1kHz, not Kokoro/Dummy's 24000Hz (`Audio8Model.sample_rate`,
   which the runner exposes as `SAMPLE_RATE`).
2. The model pool contains independent replicas because the model mutates
   per-generation caches. The runner lets calls through concurrently and the
   pool assigns each job an exclusive replica.

`transformers` itself is only imported inside `_get_model()`, not at this
module's top level - though it's already an indirect hard dependency of
this app regardless (the `kokoro` package imports it internally), so that
isn't actually deferring much on its own. What genuinely stays deferred
until the first local generation: `AutoModel.from_pretrained(...)`
actually running - the network fetch (first run) and the model weights
landing in memory - so a user who never switches to this engine never pays
that cost merely by the `kokoro_hf.engines` package registering it at
startup. Loads with `trust_remote_code=True` (the model ships custom
modeling code in its HF repo) - see this module's sibling
kokoro_hf/engine/asr.py for the same note about what that means.
"""
from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Optional

import numpy as np

from kokoro_hf.engine.caching import voice_fingerprint
from kokoro_hf.engine.runner import EngineRunner, ModelBase
from kokoro_hf.engine.paths import ensure_private_dir
from kokoro_hf.engines.base import (
    BackendHooksMixin, ConfigField, ConfigFieldType, EngineCapabilities, Synthesis, common_fields,
)
from kokoro_hf.engines.registry import register_engine
from kokoro_hf.engines.audio8_hf import Audio8SpaceRun, DEFAULT_SPACE_BATCH, MAX_SPACE_BATCH
from kokoro_hf.engines.voice_store import ReferenceStore

TTS_MODEL_ID = "Audio8/Audio8-TTS-Preview-0.6b"
_model_revision = None
SAMPLE_RATE = 44100
# Worker threads handle queueing, reference-code preparation, file I/O and
# post-processing. Expose the machine's logical CPU count instead of the old
# fixed limit of four so users can tune that work for their system.
AUDIO8_MAX_THREADS = max(1, os.cpu_count() or 4)
AUDIO8_MAX_GPU_WORKERS = 4

# Where a `.tbaw` project keeps the references it bundles (relative to the
# project dir; Claude/old/PLAN_tbaw_bundle.md section 2).
PROJECT_REFS_SUBDIR = "engines/audio8/refs"

# Saved wav+transcript voice references live as sidecar file pairs here:
# <AUDIO8_REFS_DIR>/<name>.wav and <AUDIO8_REFS_DIR>/<name>.txt. Mirrors
# runtime.CUSTOM_VOICES_DIR's flat, name-keyed convention, just with
# two files per entry instead of one .pt. Read qualified (module-global, not
# rebound to a local default) so tests can monkeypatch
# `kokoro_hf.engines.audio8_tts.AUDIO8_REFS_DIR` the same way
# `isolated_dirs` monkeypatches `runtime.CUSTOM_VOICES_DIR`.
AUDIO8_REFS_DIR = os.path.join("custom_voices", "audio8_refs")


def _ref_codes_cache_dir() -> str:
    """Persisted cache of *encoded* reference audio ("reference codes" - see
    `Audio8Engine._reference_codes_path`/module docstring below): one `.npy`
    per distinct reference wav's content, named by its `voice_fingerprint`
    (sha256-based, mtime-cached) rather than by reference name, so re-saving
    a reference under a new name (or two references sharing identical
    audio) reuses the same cache entry, and re-saving one *name* with
    different audio correctly misses. Gated by the "cache_reference_codes"
    config field (Audio8BackendAdapter.get_config_schema) - default on. Like
    `CACHE_DIR`, this grows unbounded; no eviction policy yet (ROADMAP).

    Nested under the *current* `AUDIO8_REFS_DIR`, resolved fresh on every
    call (not baked in as a module-level constant at import time) so that
    tests monkeypatching `AUDIO8_REFS_DIR` (see `isolated_audio8_refs` in
    tests/test_engines_audio8.py) redirect this cache too, the same way
    they already redirect reference wav/transcript storage - otherwise this
    would keep writing into the real `custom_voices/audio8_refs/` regardless
    of that patch.
    """
    return os.path.join(AUDIO8_REFS_DIR, ".ref_codes_cache")

# The model's supported languages (per its model card) - passed through as
# plain strings to whatever `language=` argument the processor expects.
# There's no published short-code table for this model the way Kokoro has
# single-letter lang codes, so the value *is* the display label; worth
# double-checking against the processor's actual accepted values on first
# real run.
AUDIO8_LANGUAGE_CHOICES = [
    (name, name) for name in (
        "English", "Chinese", "Cantonese", "French", "German", "Italian",
        "Japanese", "Korean", "Dutch", "Polish", "Spanish",
    )
]


# CRUD over the saved wav+transcript pairs: the global `AUDIO8_REFS_DIR`
# (read at call time, so a test's patch reaches it) and a project's
# `engines/audio8/refs/`. The generic `ReferenceStore`; the name stays for
# the code and tests that use it.
Audio8ReferenceStore = ReferenceStore("audio8", global_dir=lambda: AUDIO8_REFS_DIR)


# --- Shared model singleton -------------------------------------------------
#
# The model pool is loaded process-wide. Each replica is used by only one
# generation call at a time because Audio8 mutates generation caches on the
# model instance. Separate replicas allow true concurrent GPU jobs without
# sharing those mutable caches.
_model_lock = threading.RLock()
_model = None
_processor = None
_model_device = None
_model_pool = []
_model_pool_busy = []
_model_pool_cv = threading.Condition()
_local_render_count = 0


@contextmanager
def _local_render():
    """Keep CUDA replicas alive only while local render work owns them."""
    global _local_render_count, _model, _model_device
    with _model_lock:
        _local_render_count += 1
    try:
        yield
    finally:
        with _model_lock, _model_pool_cv:
            _local_render_count -= 1
            if (_local_render_count == 0 and getattr(_model_device, "type", None) == "cuda"
                    and not any(_model_pool_busy)):
                import torch

                _model = _model_device = None
                _model_pool.clear()
                _model_pool_busy.clear()
                torch.cuda.empty_cache()


def _resolve_device(device=None):
    """Resolve the GUI device setting to a torch device.

    Audio8 used to ignore the device passed by EngineRunner, which left the
    model and all generation tensors on CPU even when the application was set
    to CUDA. Keep ``auto`` conservative and fall back to CPU when CUDA is not
    available (for example on a CPU-only machine or a CPU-only torch wheel).
    """
    import torch

    requested = str(device or "auto").lower()
    if requested == "cuda" or requested.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise RuntimeError("Audio8 was configured for CUDA, but torch reports no CUDA device.")
        return torch.device(requested)
    if requested == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _automatic_gpu_batch_size(device=None):
    """Choose a conservative throughput target from installed CUDA memory."""
    import torch

    resolved = _resolve_device(device)
    if resolved.type != "cuda":
        return 1
    memory_gib = torch.cuda.get_device_properties(resolved).total_memory / (1024 ** 3)
    if memory_gib >= 16:
        return 8
    if memory_gib >= 7:
        return 4
    if memory_gib >= 5:
        return 2
    return 1


def _get_model(device=None, on_status=None):
    global _model, _processor, _model_device, _model_pool
    with _model_lock:
        target_device = _resolve_device(device if device is not None else _model_device)
        if _model is not None:
            if _model_device != target_device:
                for pooled_model in _model_pool:
                    pooled_model.to(target_device)
                _model_device = target_device
            return _model, _processor
        try:
            from transformers import AutoModel, AutoProcessor
        except ImportError as e:
            raise RuntimeError(
                "The Audio8 engine needs the 'transformers' package "
                "(pip install -r requirements.txt)."
            ) from e
        # Track the attempted device so a failed CUDA load can release its allocator cache.
        _model_device = target_device
        try:
            if on_status:
                on_status("Audio8: checking locally cached model files…", False)
            processor = _processor or _from_pretrained_cached_first(AutoProcessor, on_status)
            if on_status:
                on_status("Audio8: loading model and codec…", False)
            model = _load_model_instance(AutoModel, target_device, on_status)
        except Exception as e:
            if on_status:
                on_status(f"Audio8: model setup failed: {e}", True)
            raise RuntimeError(f"Failed to load {TTS_MODEL_ID}: {e}") from e
        _model, _processor, _model_device = model, processor, target_device
        with _model_pool_cv:
            _model_pool[:] = [model]
            _model_pool_busy[:] = [False]
            _model_pool_cv.notify_all()
        if on_status:
            on_status("Audio8: model ready. Generating audio…", False)
        return _model, _processor


def _from_pretrained_cached_first(loader, on_status=None):
    """Avoid Hub metadata requests when the local Audio8 cache is complete."""
    revision = {"revision": _model_revision} if _model_revision else {}
    try:
        return loader.from_pretrained(TTS_MODEL_ID, trust_remote_code=True, local_files_only=True, **revision)
    except OSError:
        if on_status:
            on_status("Audio8: cached files incomplete; downloading missing files…", False)
        return loader.from_pretrained(TTS_MODEL_ID, trust_remote_code=True, **revision)


def _load_model_instance(auto_model, target_device, on_status=None):
    model = _from_pretrained_cached_first(auto_model, on_status)
    model = model.to(target_device)
    model.eval()
    return model


def _ensure_model_pool(size):
    """Load independent model replicas for safe concurrent inference."""
    size = max(1, min(int(size or 1), AUDIO8_MAX_GPU_WORKERS))
    with _model_lock:
        _get_model(_model_device)
        if len(_model_pool) >= size:
            return
        from transformers import AutoModel
        while len(_model_pool) < size:
            model = _load_model_instance(AutoModel, _model_device)
            with _model_pool_cv:
                _model_pool.append(model)
                _model_pool_busy.append(False)
                _model_pool_cv.notify()


@contextmanager
def _acquire_model(primary):
    """Borrow one model replica; each replica is used by one job at a time."""
    if primary is not _model:
        # Standalone substitutes can supply their own model without a pool.
        yield primary
        return
    with _model_pool_cv:
        while True:
            for index, busy in enumerate(_model_pool_busy):
                if not busy:
                    _model_pool_busy[index] = True
                    model = _model_pool[index]
                    break
            else:
                _model_pool_cv.wait()
                continue
            break
    try:
        yield model
    finally:
        # Audio8 leaves its last batch's KV tensors on the attention modules.
        for module in model.modules():
            if getattr(module, "kv_cache", None) is not None:
                module.kv_cache = None
        with _model_pool_cv:
            _model_pool_busy[index] = False
            _model_pool_cv.notify()


def _move_inputs_to_device(inputs, device):
    """Move a Transformers BatchEncoding (or a test double) to the model."""
    if hasattr(inputs, "to"):
        return inputs.to(device)
    return {
        key: value.to(device) if hasattr(value, "to") else value
        for key, value in inputs.items()
    }


class Audio8Model(ModelBase):
    """Audio8 as a `SynthesisModel`: a pooled CUDA model, 44.1kHz,
    no word timings. `synthesize` goes through the engine's
    `generate_segment` (and its reference-codes cache), looked up by name so
    a test's patch on the engine takes effect."""

    engine_id = "audio8"
    sample_rate = SAMPLE_RATE
    # Audio8Engine.acquire_model() provides per-replica exclusivity; do not
    # mark this shared or EngineRunner will serialize all jobs before they
    # reach the pool.
    concurrency = "per_thread"
    supports_batch_synthesis = True
    display_name = "Audio8 TTS"

    def __init__(self, engine: "Audio8Engine"):
        self._engine = engine

    def loading_message(self):
        return None

    def load(self, lang_code, device):
        self._engine.local_device = device
        return True

    def ready_message(self, lang_code):
        return "Audio8 TTS ready."

    def load_error(self, error, lang_code):
        return f"Audio8 model load failed: {error}"

    def synthesize(self, text, voice, speed, lang_code, params):
        """`voice` is an already resolved reference wav path; its transcript
        is read from the sidecar `.txt` here."""
        if params.get("render_location") == "space":
            return next(self.iter_space_synthesis([text], params))
        transcript = self._engine.resolve_voice_transcript(voice)
        return Synthesis(self._engine.generate_segment(text, voice, transcript, speed, lang_code), [])

    def iter_space_synthesis(self, texts, config):
        from kokoro_hf.engines.audio8_pool import validate_audio

        voice = config.get("voice")
        transcript = self._engine.resolve_voice_transcript(voice)
        options = {key: config.get(key, default) for key, default in (
            ("max_new_tokens", 1024), ("temperature", 0.8), ("top_p", 0.95), ("top_k", 50),
            ("fast_cuda_matmul", False),
        )}
        with self._engine.space_run(config) as run:
            start = 0
            while start < len(texts):
                end = start + run.batch_size
                for audio in run.render(texts[start:end], voice, transcript, options):
                    validate_audio(audio)
                    yield Synthesis(audio, [])
                start = end

    def synthesize_batch(self, texts, voice, speed, lang_code, params):
        transcript = self._engine.resolve_voice_transcript(voice)
        batch_size = max(1, int(getattr(self._engine, "gpu_batch_size", 1)))
        if batch_size == 1:
            return [Synthesis(self._engine.generate_segment(text, voice, transcript, speed, lang_code), [])
                    for text in texts]
        audio_items = []
        for start in range(0, len(texts), batch_size):
            audio_items.extend(self._engine._generate_batch_with_retry(
                texts[start:start + batch_size], voice, transcript, speed, lang_code,
            ))
        return [Synthesis(audio, []) for audio in audio_items]

    def engine_version(self):
        return self._engine.engine_version()

    def cache_key_extra(self, config):
        return self._engine.cache_key_extra(config)

    def resolve_voice_path(self, name, project_dir=None):
        return self._engine.resolve_voice_path(name, project_dir)


class Audio8Engine(EngineRunner):
    """The `EngineRunner` around `Audio8Model`, plus what's Audio8's own:
    the reference-codes cache, the sampling knobs, and the two segment-key
    hooks that differ from Kokoro, `engine_version` (the model id) and
    `cache_key_extra` (reference transcript + sampling knobs)."""

    def __init__(self):
        super().__init__(Audio8Model(self))
        self.pipeline = False  # not ready until init_pipeline_async loads the model
        self.local_device = None

        # Whether `generate_segment` should reuse a persisted, content-keyed
        # encoding of the reference wav instead of re-running the model's
        # audio encoder on every segment (see `_reference_codes_path`).
        # `process_chunk_task` overwrites this from `config['cache_reference_codes']`
        # each run - the `True` here only matters for callers that skip
        # `process_chunk_task` (e.g. calling `generate_segment` directly).
        self.cache_reference_codes = True

        # `ArkttsModel.generate`/`generate_audio` sampling knobs, exposed as
        # config fields (Audio8BackendAdapter.get_config_schema, "Generation"
        # group) rather than hardcoded - `process_chunk_task` overwrites
        # these from `config` each run, same pattern as `cache_reference_codes`
        # above. Defaults match this engine's original hardcoded values,
        # except `max_new_tokens` (was 4096, clamped internally to whatever
        # room is left under the model's `max_seq_len=2048` anyway - 1024
        # is a more honest default that still leaves prompt room).
        self.max_new_tokens = 1024
        self.temperature = 0.8
        self.top_p = 0.95
        self.top_k = 50
        self.gpu_workers = 1
        self.gpu_batch_size = 1
        self.fast_cuda_matmul = False
        self._batch_cv = threading.Condition()
        self._batch_queue = []

        # Project dir whose bundled references were last encoded into the
        # ref-codes cache (see `warm_reference_codes`).
        self._warmed_project_dir = None

    @contextmanager
    def space_run(self, config):
        existing = config.get("_audio8_space_run")
        if existing is not None:
            yield existing
            return
        with Audio8SpaceRun(self.cancel_event, config.get("space_batch_size", DEFAULT_SPACE_BATCH), self.on_status) as run:
            yield run

    async def generate_preview(self, text, voice, speed, output_path, extra_config=None, **kwargs):
        config = dict(extra_config or {})
        if config.get("render_location") != "space":
            with _local_render():
                return await super().generate_preview(text, voice, speed, output_path, config, **kwargs)
        self.cancel_event.clear()
        with self.space_run(config) as run:
            config["_audio8_space_run"] = run
            return await super().generate_preview(text, voice, speed, output_path, config, **kwargs)

    async def generate_dirty_clips(self, clips_with_configs, progress_callback=None):
        if clips_with_configs and clips_with_configs[0][2].get("render_location") == "pool":
            from kokoro_hf.engines.audio8_pool import render_pool

            self.cancel_event.clear()
            return await render_pool(self, clips_with_configs, super().generate_dirty_clips, progress_callback)
        if not clips_with_configs or clips_with_configs[0][2].get("render_location") != "space":
            with _local_render():
                if not clips_with_configs:
                    return []
                # A GPU batch needs this many clip workers to arrive together.
                # The GPU still uses one model replica unless explicitly changed.
                config = clips_with_configs[0][2]
                batch_size = self._configured_batch_size(config)
                items = [(cid, text, {**clip_config,
                                      "num_threads": max(batch_size, clip_config.get("num_threads") or 1)})
                         for cid, text, clip_config in clips_with_configs]
                return await super().generate_dirty_clips(items, progress_callback)
        self.cancel_event.clear()
        with self.space_run(clips_with_configs[0][2]) as run:
            first_config = clips_with_configs[0][2]
            workers = min(len(clips_with_configs), MAX_SPACE_BATCH,
                          max(run.batch_size, first_config.get("num_threads") or 1))
            # Clip workers block while awaiting the Space. A shared asyncio
            # pool can run out of workers before one GPU request fills.
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="audio8-space-clip") as executor:
                items = [(cid, text, {**config, "_audio8_space_run": run,
                                      "_clip_executor": executor, "num_threads": workers})
                         for cid, text, config in clips_with_configs]
                return await super().generate_dirty_clips(items, progress_callback)

    async def _process_text_async(self, text, config):
        if config.get("render_location") != "space":
            with _local_render():
                batch_size = self._configured_batch_size(config)
                local_config = {**config, "num_threads": max(batch_size, config.get("num_threads") or 1)}
                return await super()._process_text_async(text, local_config)
        with self.space_run(config) as run:
            return await super()._process_text_async(text, {**config, "_audio8_space_run": run})

    def _local_model(self):
        if _resolve_device(self.local_device).type == "cuda":
            import torch
            torch.set_float32_matmul_precision("high" if self.fast_cuda_matmul else "highest")
        # Keep the no-callback call shape compatible with lightweight model
        # loaders used by integrations and tests; real status callbacks still
        # receive first-load progress.
        if self.local_device:
            return (_get_model(self.local_device, self.on_status) if self.on_status
                    else _get_model(self.local_device))
        return _get_model(on_status=self.on_status) if self.on_status else _get_model()

    def _configured_batch_size(self, config):
        requested = int(config.get("gpu_batch_size", 0) or 0)
        if requested:
            return max(1, min(requested, 8))
        return _automatic_gpu_batch_size(self.local_device)

    def _generate_batch_with_retry(self, texts, ref_wav_path, ref_transcript, speed, lang_code):
        try:
            return self.generate_segments_batch(texts, ref_wav_path, ref_transcript, speed, lang_code)
        except Exception as exc:
            import torch
            if not isinstance(exc, torch.cuda.OutOfMemoryError) or len(texts) == 1:
                raise
            torch.cuda.empty_cache()
            if self.on_status:
                self.on_status("Audio8: GPU memory full; retrying a smaller batch…", False)
            midpoint = len(texts) // 2
            return (self._generate_batch_with_retry(texts[:midpoint], ref_wav_path, ref_transcript, speed, lang_code)
                    + self._generate_batch_with_retry(texts[midpoint:], ref_wav_path, ref_transcript, speed, lang_code))

    def _queue_segment(self, text, ref_wav_path, ref_transcript, speed, lang_code):
        """Combine nearby clip requests with matching reference and sampling settings."""
        key = (ref_wav_path, ref_transcript, speed, lang_code,
               self.max_new_tokens, self.temperature, self.top_p, self.top_k,
               self.fast_cuda_matmul)
        request = {"text": text, "key": key, "done": False}
        with self._batch_cv:
            self._batch_queue.append(request)
            self._batch_cv.notify_all()
            while not request["done"]:
                if self._batch_queue and self._batch_queue[0] is request:
                    deadline = time.monotonic() + 0.05
                    while len(self._batch_queue) < self.gpu_batch_size:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            break
                        self._batch_cv.wait(remaining)
                    group = [item for item in self._batch_queue
                             if item["key"] == key][:self.gpu_batch_size]
                    for item in group:
                        self._batch_queue.remove(item)
                    self._batch_cv.notify_all()
                    break
                self._batch_cv.wait()
            if request["done"]:
                if "error" in request:
                    raise request["error"]
                return request["result"]
        try:
            outputs = self._generate_batch_with_retry(
                [item["text"] for item in group], ref_wav_path, ref_transcript, speed, lang_code,
            )
            if len(outputs) != len(group):
                raise RuntimeError("Audio8 returned the wrong number of audio clips")
            for item, output in zip(group, outputs):
                item["result"] = output
        except BaseException as exc:
            for item in group:
                item["error"] = exc
        finally:
            with self._batch_cv:
                for item in group:
                    item["done"] = True
                self._batch_cv.notify_all()
        if "error" in request:
            raise request["error"]
        return request["result"]

    # -- segment_key hooks (see kokoro_hf/engine/caching.py) --------------

    def engine_version(self) -> str:
        """The model id, not a package version: `transformers` is the
        package and its version says nothing about these weights."""
        return TTS_MODEL_ID

    def cache_key_extra(self, config: dict) -> dict:
        """The reference transcript (the same wav with a corrected
        transcript generates differently) and the sampling knobs. Read from
        `config`, with the schema defaults, so the dirty check and the
        engine see one set of values."""
        ref_wav = config.get("voice")
        if ref_wav and not (os.path.isabs(ref_wav) and os.path.isfile(ref_wav)):
            ref_wav = self.resolve_voice_path(ref_wav, config.get("project_dir"))
        extra = {
            # Stock attention and sampling replace the previous optimized inference path.
            "inference_revision": 2,
            "ref_transcript": self.resolve_voice_transcript(ref_wav),
            "max_new_tokens": config.get("max_new_tokens", 1024),
            "temperature": config.get("temperature", 0.8),
            "top_p": config.get("top_p", 0.95),
            "top_k": config.get("top_k", 50),
            "fast_cuda_matmul": config.get("fast_cuda_matmul", False),
        }
        if config.get("render_location") == "space":
            extra["space_audio_revision"] = 3
        if config.get("render_location") == "pool":
            extra["pool_audio_revision"] = 2
        return extra

    def warm_reference_codes(self, project_dir: Optional[str]) -> None:
        """Encodes every reference the project carries into
        `_ref_codes_cache_dir()` if it isn't there yet. Called from the
        first generate after a project opens (`process_chunk_task`), when
        the model is loaded anyway; never from `on_project_opened`."""
        if not project_dir or not self.cache_reference_codes:
            return
        refs_dir = os.path.join(project_dir, *PROJECT_REFS_SUBDIR.split("/"))
        if not os.path.isdir(refs_dir):
            return
        for f in os.listdir(refs_dir):
            if f.endswith(".wav"):
                wav = os.path.abspath(os.path.join(refs_dir, f))
                self._reference_codes_path(wav, self.resolve_voice_transcript(wav))

    def resolve_voice_path(self, voice_name: str, project_dir: Optional[str] = None) -> str:
        """Resolves a saved reference name to its absolute wav path
        (sanitized-basename convention, matching
        `VoiceMixingMixin.resolve_voice_path`), project-local first. Falls back to treating
        `voice_name` as a literal existing file path (a wav dropped straight
        into the Voice Reference dock and generated with before ever being
        saved under a name), and finally to returning it unchanged (will
        fail clearly at generation time rather than silently). Tolerates a
        falsy `voice_name` (e.g. the Voice dropdown is empty because no
        reference has been saved yet) by returning it as-is rather than
        raising here - the resulting generation failure is reported through
        the normal per-chunk error path (`_process_text_async`'s
        `asyncio.gather(..., return_exceptions=True)`) instead of crashing
        synchronously on the Qt main thread inside `start_conversion`."""
        if not voice_name:
            return voice_name
        safe_name = os.path.basename(voice_name)
        saved_path = Audio8ReferenceStore.find_wav(safe_name, project_dir)
        if saved_path:
            return saved_path
        if os.path.isabs(voice_name) and os.path.isfile(voice_name):
            return voice_name
        # Neither a saved reference nor an existing absolute file: return the
        # sanitized basename, not the raw string, so a preset-supplied
        # relative/UNC path can't be used as a literal path downstream (same
        # traversal fix as VoiceMixingMixin.resolve_voice_path - see
        # Claude/SECURITY_AUDIT.md). This still "fails clearly at generation
        # time" per the docstring above, just without ever touching the
        # unsanitized string first.
        return safe_name

    def resolve_voice_transcript(self, resolved_voice_path: str) -> str:
        """Given an already-*resolved* reference wav path (see
        `resolve_voice_path`), returns the transcript from its sidecar
        `.txt` file (same base name, `.wav` -> `.txt`), or `""` if none
        exists (including when `resolved_voice_path` itself is falsy)."""
        if not resolved_voice_path:
            return ""
        return Audio8ReferenceStore.read_transcript_file(os.path.splitext(resolved_voice_path)[0] + ".txt")

    @_local_render()
    def _reference_codes_path(self, ref_wav_path: str, ref_transcript: str) -> Optional[str]:
        """Returns the path to a persisted `.npy` of `ref_wav_path`'s
        *encoded* reference ("reference codes" - `ArkttsModel.encode_audio`'s
        output), computing and caching it on first use under
        `_ref_codes_cache_dir()`. Returns `None` when caching isn't
        applicable (no on-disk wav to fingerprint, no transcript to run the
        one-off encode with) or if the encode itself fails - the caller
        falls back to passing raw `reference_audio` on every call in that
        case, exactly like before this cache existed.

        This is the one genuine "reference audio -> tensor" step: the model
        encodes `reference_audio_values` into `reference_codes` via its own
        audio codec (`ArkttsModel.encode_audio`, a real forward pass through
        `ArkttsCodec` - not free) inside `_prepare_prompt` on *every*
        `generate`/`generate_audio` call that's given raw audio. Passing
        `reference_codes=` instead (which `ArkttsProcessor.__call__` accepts
        as a path it `np.load`s itself, per `processing_arktts.py`) skips
        that re-encode entirely - the same reference wav produces identical
        codes every time, so encoding it once and reusing the codes across
        every segment/chunk that shares a voice reference is a correctness-
        preserving cache, not an approximation.
        """
        if not ref_wav_path:
            return None
        fp = voice_fingerprint(ref_wav_path)
        if fp == ref_wav_path:
            return None  # not an existing absolute file - can't fingerprint/cache it
        cache_dir = _ref_codes_cache_dir()
        cache_path = os.path.join(cache_dir, f"{fp}.npy")
        if os.path.isfile(cache_path):
            return cache_path
        if not ref_transcript:
            return None  # a reference-conditioned encode requires reference_text too

        try:
            primary, processor = self._local_model()
            with _acquire_model(primary) as model:
                trimmed = self._encode_reference(model, processor, ref_wav_path, ref_transcript)
            ensure_private_dir(cache_dir, fallback=False)
            np.save(cache_path, trimmed)
        except Exception as e:
            print(f"Audio8 reference-codes cache write error: {e}")
            return None
        return cache_path

    @staticmethod
    def _encode_reference(model, processor, voice, transcript):
        probe = processor(text="x", reference_audio=voice, reference_text=transcript, return_tensors="pt")
        probe = _move_inputs_to_device(probe, _model_device)
        codes, lengths = model.encode_audio(probe["reference_audio_values"], probe["reference_audio_lengths"])
        return codes[0, :, :int(lengths[0])].detach().cpu().numpy().astype(np.int64)

    @_local_render()
    def generate_segments_batch(self, texts, ref_wav_path: str, ref_transcript: str,
                                speed: float, lang_code: str, *, require_finished=False,
                                reference_cache=None, timings=None) -> list[np.ndarray]:
        """Generate compatible pieces in one Audio8 batch on one replica."""
        texts = list(texts)
        if not texts:
            return []
        start = time.monotonic()
        primary, processor = self._local_model()
        if timings is not None:
            timings["model"] += time.monotonic() - start
        cached_codes_path = (
            self._reference_codes_path(ref_wav_path, ref_transcript)
            if self.cache_reference_codes else None
        )
        outputs = []
        with _acquire_model(primary) as model:
            start = time.monotonic()
            if reference_cache is not None and ref_wav_path and ref_transcript:
                import torch
                key = (voice_fingerprint(ref_wav_path), ref_transcript)
                codes = reference_cache.get(key)
                if codes is None:
                    precision = torch.get_float32_matmul_precision()
                    try:
                        torch.set_float32_matmul_precision("highest")
                        codes = self._encode_reference(model, processor, ref_wav_path, ref_transcript)
                    finally:
                        torch.set_float32_matmul_precision(precision)
                    reference_cache[key] = codes
                    if len(reference_cache) > 8:
                        reference_cache.popitem(last=False)
                reference_cache.move_to_end(key)
                inputs = processor(text=texts, reference_codes=[codes] * len(texts),
                                   reference_text=ref_transcript, return_tensors="pt")
            elif cached_codes_path:
                inputs = processor(
                    text=texts, reference_codes=cached_codes_path,
                    reference_text=ref_transcript or None, return_tensors="pt",
                )
            else:
                inputs = processor(
                    text=texts,
                    reference_audio=ref_wav_path or None,
                    reference_text=ref_transcript or None, return_tensors="pt",
                )
            inputs = _move_inputs_to_device(inputs, _model_device)
            if timings is not None:
                timings["prepare"] += time.monotonic() - start
            start = time.monotonic()
            options = dict(max_new_tokens=self.max_new_tokens, temperature=self.temperature,
                           top_p=self.top_p, top_k=self.top_k)
            if require_finished:
                import torch
                try:
                    result = model.generate(**inputs, **options, return_dict_in_generate=True)
                finally:
                    torch.set_float32_matmul_precision("highest")
                    # The pinned model allocates fresh KV caches on each call.
                    # Release these before decoding or retrying a smaller batch.
                    for module in model.modules():
                        if getattr(module, "kv_cache", None) is not None:
                            module.kv_cache = None
                if not result.finished.all().item():
                    raise RuntimeError("Audio8 reached the token limit. Try a shorter segment.")
                if timings is not None:
                    timings["generate"] += time.monotonic() - start
                start = time.monotonic()
                waveforms, lengths = model.decode_audio(result.codes)
            else:
                waveforms, lengths, _codes = model.generate_audio(**inputs, **options)
            for index in range(len(texts)):
                audio = waveforms[index, : lengths[index]].detach().cpu().numpy()
                outputs.append(np.asarray(audio, dtype=np.float32).reshape(-1))
            if timings is not None:
                timings["decode"] += time.monotonic() - start
        return outputs

    @_local_render()
    def generate_segment(self, text: str, ref_wav_path: str, ref_transcript: str,
                          speed: float, lang_code: str) -> np.ndarray:
        """Runs one segment through an exclusively borrowed model replica.
        Returns mono float32 audio at
        `SAMPLE_RATE`.

        Checked against the installed model's actual `processing_arktts.py`/
        `modeling_arktts.py` (the model card guess this originally shipped
        with was wrong on every point below):

        - The processor's real kwargs are `reference_audio`/`reference_text`,
          not `ref_audio`/`ref_text`.
        - Neither `ArkttsProcessor.__call__` nor `ArkttsModel.generate` take
          a `language` or `speed` argument at all - both raise `TypeError`
          on any kwarg they don't recognize, which is what surfaced as
          "Unexpected processor arguments: [...]". `speed`/`lang_code` stay
          in this method's signature only so it keeps matching
          `SynthesisModel.synthesize`'s generic
          `(text, voice, speed, lang_code)` shape shared with Kokoro/Dummy -
          the model always synthesizes at its own pace and infers language
          from the text itself, so both are accepted here and silently
          unused rather than forwarded.
        - `processor.decode(...)` is just `tokenizer.decode` (text token
          decoding) - it was never how to get audio out. The real path is
          `model.generate(**inputs)` -> codes -> `model.decode_audio(codes)`,
          or the combined `model.generate_audio(**inputs, ...)` used below,
          which returns `(waveforms, lengths, codes)` directly.

        When `self.cache_reference_codes` is on (see `process_chunk_task`),
        looks up/populates a persisted reference-codes cache first (see
        `_reference_codes_path`) and passes `reference_codes=` instead of
        `reference_audio=`/`reference_text=` on a hit - same output, skips
        re-encoding the reference wav through the model's audio codec.
        """
        if self.gpu_batch_size > 1 and _resolve_device(self.local_device).type == "cuda":
            return self._queue_segment(text, ref_wav_path, ref_transcript, speed, lang_code)
        primary, processor = self._local_model()
        cached_codes_path = (
            self._reference_codes_path(ref_wav_path, ref_transcript)
            if self.cache_reference_codes else None
        )
        with _acquire_model(primary) as model:
            if cached_codes_path:
                # `reference_text` isn't only an input to the audio encode -
                # `ArkttsProcessor._prompt_segments` bakes it into the *text*
                # prompt tokens whenever `has_reference` is True (set by
                # either `reference_audio` or `reference_codes`), so it's
                # still required here even though the audio side is cached.
                inputs = processor(
                    text=text, reference_codes=cached_codes_path,
                    reference_text=ref_transcript or None, return_tensors="pt",
                )
            else:
                inputs = processor(
                    text=text,
                    reference_audio=ref_wav_path or None,
                    reference_text=ref_transcript or None,
                    return_tensors="pt",
                )
            inputs = _move_inputs_to_device(inputs, _model_device)
            waveforms, lengths, _codes = model.generate_audio(
                **inputs, max_new_tokens=self.max_new_tokens, temperature=self.temperature,
                top_p=self.top_p, top_k=self.top_k,
            )
            audio = waveforms[0, : lengths[0]].detach().cpu().numpy()

        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        return audio

    def process_chunk_task(self, chunk_data, progress_callback):
        """`CachingMixin.process_chunk_task` with this engine's per-run
        state read off `config` first: `cache_reference_codes` and the
        sampling knobs `generate_segment` uses (also what `cache_key_extra`
        folds into the key, so a stale segment cached under old values
        misses rather than serving old audio). The first chunk after a
        project opens also warms the reference-codes cache from the
        project's own refs (grill TB7, revised: derived data lives in this
        machine's cache, so a flag written on another machine is ignored)."""
        _index, _text, config = chunk_data
        if config.get("render_location") == "space" or config.get("_audio8_space_run") is not None:
            with self.space_run(config) as run:
                return super().process_chunk_task(
                    (_index, _text, {**config, "_audio8_space_run": run}), progress_callback,
                )
        with _local_render():
            return self._process_local_chunk(chunk_data, progress_callback)

    def _process_local_chunk(self, chunk_data, progress_callback):
        _, _, config = chunk_data
        self.cache_reference_codes = config.get('cache_reference_codes', True)
        self.max_new_tokens = config.get('max_new_tokens', 1024)
        self.temperature = config.get('temperature', 0.8)
        self.top_p = config.get('top_p', 0.95)
        self.top_k = config.get('top_k', 50)
        self.fast_cuda_matmul = config.get('fast_cuda_matmul', False)
        self.gpu_workers = max(1, min(config.get('gpu_workers', 1), AUDIO8_MAX_GPU_WORKERS))
        self.gpu_batch_size = self._configured_batch_size(config)
        if self.gpu_workers > 1:
            try:
                self._local_model()
                _ensure_model_pool(self.gpu_workers)
            except Exception as e:
                print(f"Audio8 concurrent model pool unavailable: {e}")
        project_dir = config.get("project_dir")
        if project_dir and project_dir != self._warmed_project_dir:
            self._warmed_project_dir = project_dir
            try:
                self.warm_reference_codes(project_dir)
            except Exception as e:
                print(f"Audio8 reference warm-up skipped: {e}")
        return super().process_chunk_task(chunk_data, progress_callback)

class Audio8BackendAdapter(BackendHooksMixin):
    id = "audio8"
    display_name = "Audio8 TTS (voice cloning)"
    capabilities = EngineCapabilities(
        supports_voice_mixing=False,
        supports_voice_cloning=True,
        supports_multi_speaker_script=True,
        is_local_model=True,
        supports_jit_streaming=False,
        # The model synthesizes at its own pace (see `generate_segment`).
        supports_speed=False,
    )

    voice_kind = "reference"
    voice_store = Audio8ReferenceStore

    def __init__(self, engine: Optional[Audio8Engine] = None):
        self._engine = engine if engine is not None else Audio8Engine()

    @property
    def engine(self):
        return self._engine

    @classmethod
    def get_config_schema(cls) -> list:
        return [
            ConfigField("lang_code", "Language", ConfigFieldType.CHOICE,
                        default="English", choices=list(AUDIO8_LANGUAGE_CHOICES), group="Generation"),
            ConfigField("voice", "Voice Reference", ConfigFieldType.CHOICE,
                        default=None, group="Generation"),
            # The worker pool handles queueing, reference-code preparation,
            # I/O and post-processing. Allow tuning up to the machine's
            # logical CPU count.
            *common_fields(max_threads=AUDIO8_MAX_THREADS, pitch=False),
            ConfigField("render_location", "Render Location", ConfigFieldType.CHOICE,
                        default="local", choices=[("Local", "local"), ("Hugging Face Space", "space"),
                                                  ("GPU Pool (clip batches)", "pool")],
                        group="Advanced"),
            ConfigField("pool_local_gpus", "Pool: Use All Local CUDA GPUs", ConfigFieldType.BOOL,
                        default=True, group="Advanced"),
            ConfigField("pool_spaces", "Pool: Private Spaces (comma-separated)", ConfigFieldType.TEXT,
                        default="", group="Advanced"),
            ConfigField("pool_wake_spaces", "Pool: Automatically Wake (comma-separated)", ConfigFieldType.TEXT,
                        default="", group="Advanced"),
            ConfigField("space_batch_size", "Space Batch Size", ConfigFieldType.INT,
                        default=DEFAULT_SPACE_BATCH, min=1, max=MAX_SPACE_BATCH, step=1, group="Advanced"),
            ConfigField("cache_reference_codes", "Cache Reference Encoding", ConfigFieldType.BOOL,
                        default=True, group="Advanced"),
            ConfigField("gpu_workers", "Concurrent GPU Jobs", ConfigFieldType.INT,
                        default=1, min=1, max=AUDIO8_MAX_GPU_WORKERS, step=1, group="Advanced"),
            ConfigField("gpu_batch_size", "GPU Batch Size (0 = Auto)", ConfigFieldType.INT,
                        default=0, min=0, max=8, step=1, group="Advanced"),
            ConfigField("fast_cuda_matmul", "Fast CUDA Matmul", ConfigFieldType.BOOL,
                        default=False, group="Advanced"),
            # `ArkttsModel.generate`/`generate_audio` sampling knobs (see
            # `Audio8Engine.__init__`/`process_chunk_task`/`generate_segment`)
            # - model-specific, unlike everything above, so broken out into
            # their own group rather than folded into "Generation"/"Advanced".
            # `max_new_tokens` above `max_seq_len - <prompt length>` (2048
            # total, per the model's config) is clamped internally by
            # `ArkttsModel.generate` - the 2048 ceiling here just matches
            # that reality instead of offering a value that's silently capped.
            ConfigField("max_new_tokens", "Max New Tokens", ConfigFieldType.INT,
                        default=1024, min=64, max=2048, step=64, group="Model"),
            ConfigField("temperature", "Temperature", ConfigFieldType.SLIDER,
                        default=0.8, min=0.1, max=2.0, step=0.05, group="Model"),
            ConfigField("top_p", "Top P", ConfigFieldType.SLIDER,
                        default=0.95, min=0.0, max=1.0, step=0.01, group="Model"),
            ConfigField("top_k", "Top K", ConfigFieldType.INT,
                        default=50, min=0, max=200, step=1, group="Model"),
        ]

    def cancel(self) -> None:
        self._engine.cancel()


register_engine("audio8", Audio8BackendAdapter, display_name=Audio8BackendAdapter.display_name)
