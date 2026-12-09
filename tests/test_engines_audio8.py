"""Tests for the Audio8 TTS engine backend (kokoro_hf/engines/audio8_tts.py) -
a real, non-Kokoro second backend built on the same TTSEngineBackend contract
`tests/test_engine_backend.py` covers for Kokoro/Dummy.

Never touches the real `transformers`/Audio8 model - `Audio8Engine.generate_segment`
(the one method that would load/call it) is monkeypatched in every test that
exercises generation, mirroring how `fake_pipeline` keeps Kokoro's tests off
the real `kokoro.KPipeline`/eSpeak NG.
"""
import os
import concurrent.futures
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import kokoro_engine
from kokoro_hf.engines import audio8_tts, registry
from kokoro_hf.engines.audio8_tts import (
    Audio8BackendAdapter, Audio8Engine, Audio8ReferenceStore,
)
from kokoro_hf.engines.audio8_hf import Audio8SpaceError, Audio8SpaceRun, _Request
from kokoro_hf.engines.base import ConfigField, EngineCapabilities, VoiceInfo
from tests.conftest import strip_ansi


@pytest.fixture
def isolated_audio8_refs(tmp_path, monkeypatch):
    refs_dir = tmp_path / "audio8_refs"
    monkeypatch.setattr(audio8_tts, "AUDIO8_REFS_DIR", str(refs_dir))
    return refs_dir


@pytest.fixture
def audio8_engine(isolated_audio8_refs, isolated_dirs):
    e = Audio8Engine()
    yield e
    e.worker.stop()


@pytest.fixture
def a_wav(tmp_path):
    path = tmp_path / "sample.wav"
    audio = (0.1 * np.sin(2 * np.pi * 220 * np.arange(1600) / 16000)).astype(np.float32)
    sf.write(str(path), audio, 16000)
    return str(path)


# --- registration / capabilities / schema -----------------------------------

def test_audio8_registered_and_shaped_like_a_real_backend():
    assert "audio8" in registry.list_engines()
    caps = Audio8BackendAdapter.capabilities
    assert isinstance(caps, EngineCapabilities)
    assert caps.supports_voice_mixing is False
    assert caps.supports_voice_cloning is True
    assert caps.supports_multi_speaker_script is True
    assert caps.supports_jit_streaming is False


def test_get_engine_wraps_the_given_engine_instance(audio8_engine):
    backend = registry.get_engine("audio8", engine=audio8_engine)
    assert isinstance(backend, Audio8BackendAdapter)
    assert backend.engine is audio8_engine


def test_config_schema_shape(audio8_engine):
    backend = registry.get_engine("audio8", engine=audio8_engine)
    schema = backend.get_config_schema()
    assert all(isinstance(f, ConfigField) for f in schema)

    keys = {f.key for f in schema}
    assert keys == {
        "lang_code", "voice", "speed", "segment_target_words", "segment_at_paragraphs", "segment_at_sentences", "segment_at_pauses", "format", "num_threads",
        "caching", "cache_reference_codes",
        "gpu_workers", "gpu_batch_size", "fast_cuda_matmul", "render_location", "space_batch_size",
        "pool_local_gpus", "pool_spaces", "pool_wake_spaces",
        "max_new_tokens", "temperature", "top_p", "top_k",
    }

    by_key = {f.key: f for f in schema}
    # Fixed, engine-declared language list - NOT GUI-resolved like Kokoro's.
    assert by_key["lang_code"].choices is not None
    assert ("English", "English") in by_key["lang_code"].choices
    # Voice IS GUI-resolved (from saved references), same convention as Kokoro.
    assert by_key["voice"].choices is None
    # The model is shared, but worker/preprocessing parallelism can be tuned
    # up to the machine's logical CPU count.
    assert by_key["num_threads"].max == audio8_tts.AUDIO8_MAX_THREADS
    assert by_key["gpu_workers"].max == audio8_tts.AUDIO8_MAX_GPU_WORKERS
    assert by_key["gpu_batch_size"].max == 8
    assert by_key["gpu_batch_size"].default == 0
    assert by_key["fast_cuda_matmul"].default is False
    assert by_key["render_location"].default == "local"
    assert by_key["space_batch_size"].default == 16
    assert by_key["space_batch_size"].max == 512
    # Model-specific sampling knobs get their own group, not Generation/Advanced.
    assert by_key["max_new_tokens"].group == "Model"
    assert by_key["temperature"].group == "Model"
    assert by_key["top_p"].group == "Model"
    assert by_key["top_k"].group == "Model"


def test_auto_gpu_batch_size_uses_cuda_memory(monkeypatch):
    import torch
    monkeypatch.setattr(audio8_tts, "_resolve_device", lambda device: torch.device(device))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda index: types.SimpleNamespace(total_memory=8 * 1024 ** 3))
    assert audio8_tts._automatic_gpu_batch_size("cuda") == 4
    assert audio8_tts._automatic_gpu_batch_size("cpu") == 1


def test_local_gpu_queue_batches_compatible_clips(audio8_engine, monkeypatch):
    audio8_engine.gpu_batch_size = 4
    seen = []

    def fake_batch(texts, *args):
        seen.append(texts)
        return [np.array([index], dtype=np.float32) for index in range(len(texts))]

    monkeypatch.setattr(audio8_engine, "generate_segments_batch", fake_batch)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(audio8_engine._queue_segment, f"text {index}",
                            "voice.wav", "reference", 1.0, "English") for index in range(4)]
        outputs = [job.result(timeout=3) for job in jobs]
    assert seen == [["text 0", "text 1", "text 2", "text 3"]]
    assert [item.tolist() for item in outputs] == [[0.0], [1.0], [2.0], [3.0]]


def test_gpu_batch_retries_smaller_group_after_oom(audio8_engine, monkeypatch):
    import torch
    calls = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def fake_batch(texts, *args):
        calls.append(list(texts))
        if len(texts) > 2:
            raise torch.cuda.OutOfMemoryError("out of memory")
        return list(texts)

    monkeypatch.setattr(audio8_engine, "generate_segments_batch", fake_batch)
    output = audio8_engine._generate_batch_with_retry(["a", "b", "c", "d"], "", "", 1, "English")
    assert output == ["a", "b", "c", "d"]
    assert calls == [["a", "b", "c", "d"], ["a", "b"], ["c", "d"]]


def test_space_batch_splits_when_dedicated_gpu_runs_out_of_memory(tmp_path):
    import threading
    run = Audio8SpaceRun(threading.Event(), batch_size=4)
    run._client = object()
    calls = []

    def fake_request(batch):
        calls.append([item.text for item in batch])
        if len(batch) > 2:
            raise Audio8SpaceError("The Audio8 Space ran out of GPU memory for this batch.")
        return [item.text for item in batch]

    run._render_request = fake_request
    requests = [_Request(text, "voice.wav", "words", {}, ("group",), concurrent.futures.Future())
                for text in ("a", "b", "c", "d")]
    try:
        assert run._render_batch(requests) == ["a", "b", "c", "d"]
    finally:
        run.__exit__()
    assert calls == [["a", "b", "c", "d"], ["a", "b"], ["c", "d"]]


def test_local_render_releases_cuda_replicas_after_last_scope(monkeypatch):
    import torch

    model = object()
    pool = [model, object()]
    busy = [False, False]
    flushed = []
    monkeypatch.setattr(audio8_tts, "_model", model)
    monkeypatch.setattr(audio8_tts, "_model_device", torch.device("cuda"))
    monkeypatch.setattr(audio8_tts, "_model_pool", pool)
    monkeypatch.setattr(audio8_tts, "_model_pool_busy", busy)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: flushed.append(True))

    with pytest.raises(RuntimeError, match="worker failed"):
        with audio8_tts._local_render():
            with audio8_tts._local_render():
                assert audio8_tts._model is model
            assert pool and not flushed
            raise RuntimeError("worker failed")
    assert audio8_tts._model is None
    assert not pool and not busy
    assert flushed == [True]


def test_importing_module_does_not_load_the_model():
    """Importing this module (which happens at every app startup, to
    register the backend) must not trigger `AutoModel.from_pretrained`/a
    download - only `init_pipeline_async`/first generation does.
    (`transformers` itself is already an indirect hard dependency via the
    `kokoro` package, so the meaningful guarantee is "no model load", not
    "no transformers import" - see this module's docstring.)"""
    code = (
        "import kokoro_engine, kokoro_hf.engines.audio8_tts as a8; "
        "print(a8._model is None and a8._processor is None)"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             cwd=str(Path(__file__).resolve().parent.parent))
    assert result.returncode == 0, result.stderr
    assert strip_ansi(result.stdout).strip() == "True"


def test_audio8_uses_cached_model_before_contacting_hub():
    calls = []

    class CachedLoader:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls.append(kwargs)
            return object()

    audio8_tts._from_pretrained_cached_first(CachedLoader)
    assert calls == [{"trust_remote_code": True, "local_files_only": True}]


def test_audio8_downloads_only_when_local_cache_is_incomplete():
    calls = []

    class MissingLoader:
        @staticmethod
        def from_pretrained(model_id, **kwargs):
            calls.append(kwargs)
            if kwargs.get("local_files_only"):
                raise OSError("not cached")
            return object()

    audio8_tts._from_pretrained_cached_first(MissingLoader)
    assert calls == [
        {"trust_remote_code": True, "local_files_only": True},
        {"trust_remote_code": True},
    ]


# --- Audio8ReferenceStore ----------------------------------------------------

def test_reference_store_round_trip(isolated_audio8_refs, a_wav):
    assert Audio8ReferenceStore.list_references() == []


def test_reference_store_preserves_stable_versions_on_overwrite(isolated_audio8_refs, a_wav, tmp_path):
    Audio8ReferenceStore.save_reference("Alice", a_wav, "First wording.")
    second = tmp_path / "second.wav"
    second.write_bytes(Path(a_wav).read_bytes())
    Audio8ReferenceStore.save_reference("Alice", str(second), "Second wording.")

    records = Audio8ReferenceStore.list_versions("Alice")
    assert [record["id"] for record in records] == ["v002", "v001"]
    assert Audio8ReferenceStore.get_transcript("Alice@v001") == "First wording."
    assert Audio8ReferenceStore.get_transcript("Alice") == "Second wording."
    assert Path(Audio8ReferenceStore.find_wav("Alice@v001")).parts[-3:] == (".versions", "Alice", "v001.wav")

    saved_path = Audio8ReferenceStore.save_reference("Alice", a_wav, "Hello, this is Alice speaking.")
    assert os.path.exists(saved_path)
    assert Audio8ReferenceStore.list_references() == ["Alice"]
    assert Audio8ReferenceStore.get_transcript("Alice") == "Hello, this is Alice speaking."

    Audio8ReferenceStore.delete_reference("Alice")
    assert Audio8ReferenceStore.list_references() == []


def test_reference_versions_are_included_in_project_assets(isolated_audio8_refs, a_wav, tmp_path):
    Audio8ReferenceStore.save_reference("Alice", a_wav, "First wording.")
    second = tmp_path / "second.wav"
    second.write_bytes(Path(a_wav).read_bytes())
    Audio8ReferenceStore.save_reference("Alice", str(second), "Second wording.")

    assets = Audio8ReferenceStore.bundle_assets("Alice")
    paths = {asset.bundle_path for asset in assets}
    assert "engines/audio8/refs/Alice.wav" in paths
    assert "engines/audio8/refs/Alice.txt" in paths
    assert "engines/audio8/refs/Alice.versions.json" in paths
    assert "engines/audio8/refs/.versions/Alice/v001.wav" in paths
    assert "engines/audio8/refs/.versions/Alice/v001.txt" in paths


def test_reference_store_sanitizes_path_traversal_name(isolated_audio8_refs, a_wav):
    saved_path = Audio8ReferenceStore.save_reference("../../evil", a_wav, "transcript")

    # Must land inside AUDIO8_REFS_DIR under the basename, not escape it -
    # same pattern as tests/test_resolve_voice_path.py's traversal guard.
    assert os.path.exists(saved_path)
    assert os.path.dirname(saved_path) == str(isolated_audio8_refs)
    assert os.path.basename(saved_path) == "evil.wav"


def test_reference_store_ignores_incomplete_pairs(isolated_audio8_refs):
    os.makedirs(str(isolated_audio8_refs), exist_ok=True)
    (isolated_audio8_refs / "orphan.wav").write_bytes(b"not a real wav")
    assert Audio8ReferenceStore.list_references() == []


def test_get_voices_reflects_saved_references(isolated_audio8_refs, a_wav):
    backend = Audio8BackendAdapter()
    try:
        assert backend.get_voices() == []
        Audio8ReferenceStore.save_reference("Bob", a_wav, "This is Bob.")
        assert backend.get_voices() == [VoiceInfo(id="Bob", display_name="Bob", lang_code=None, is_custom=True)]
    finally:
        backend.cancel()
        backend.engine.worker.stop()


# --- Audio8Engine: resolve_voice_path / resolve_voice_transcript ------------

def test_resolve_voice_path_and_transcript_for_saved_reference(audio8_engine, isolated_audio8_refs, a_wav):
    Audio8ReferenceStore.save_reference("Carol", a_wav, "Carol's voice sample.")

    resolved = audio8_engine.resolve_voice_path("Carol")
    assert os.path.isabs(resolved)
    assert resolved.endswith("Carol.wav")

    assert audio8_engine.resolve_voice_transcript(resolved) == "Carol's voice sample."


def test_resolve_voice_path_falls_back_to_literal_file(audio8_engine, a_wav):
    # Not a saved reference name, but an existing absolute wav path - usable
    # ad-hoc even before being saved under a name.
    assert audio8_engine.resolve_voice_path(a_wav) == a_wav


def test_resolve_voice_transcript_empty_when_no_sidecar(audio8_engine, a_wav):
    assert audio8_engine.resolve_voice_transcript(a_wav) == ""


# --- Audio8Engine.process_chunk_task -----------------------------------------

def _fake_segment(monkeypatch, engine, freq=220.0, sr=44100, n=2200):
    def _gen(text, ref_wav_path, ref_transcript, speed, lang_code):
        t = np.arange(n) / sr
        return (0.1 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    monkeypatch.setattr(engine, "generate_segment", _gen)


def test_process_chunk_task_writes_44100hz_audio(audio8_engine, isolated_audio8_refs, isolated_dirs, a_wav, monkeypatch):
    Audio8ReferenceStore.save_reference("Dana", a_wav, "Dana's reference line.")
    _fake_segment(monkeypatch, audio8_engine)

    config = {
        "lang_code": "English", "voice": audio8_engine.resolve_voice_path("Dana"),
        "speed": 1.0, "filename": "out", "time_id": "1",
        "out_dir": str(isolated_dirs.out_dir), "format": "wav", "caching": False,
        "apply_fx": False,
    }
    files = audio8_engine.process_chunk_task((0, "Hello there.", config), None)

    assert len(files) == 1
    data, sr = sf.read(files[0]["path"])
    assert sr == 44100
    assert np.max(np.abs(data)) > 0.01


# process_chunk_task's own segment-cache-enabled integration test lives in
# tests/test_caching.py (the only module allowed to enable that setting -
# see tests/test_meta_caching_policy.py) as
# test_audio8_process_chunk_task_caching_keys_on_transcript.


# --- Audio8Engine: reference-codes cache (_reference_codes_path) ------------
#
# `_get_model` is monkeypatched to a lightweight fake model/processor pair,
# same "never touch the real model" convention as `_fake_segment` above, but
# one level lower - these tests exercise `_reference_codes_path`/
# `generate_segment`'s branching itself, not just its caller.

def _make_fake_model_and_processor(monkeypatch):
    import torch

    calls = {"processor": [], "encode_audio": 0, "generate_audio": []}

    def fake_processor(text, reference_audio=None, reference_text=None,
                        reference_codes=None, return_tensors="pt"):
        calls["processor"].append({
            "text": text, "reference_audio": reference_audio,
            "reference_text": reference_text, "reference_codes": reference_codes,
        })
        # Mirrors the real `ArkttsProcessor._prompt_segments` constraint:
        # `reference_text` is required whenever *either* reference kwarg is
        # given - it's baked into the text prompt tokens, not just an audio-
        # encode input. Enforcing it here is what caught the real bug where
        # the reference_codes branch dropped reference_text entirely.
        if (reference_audio is not None or reference_codes is not None) and not reference_text:
            raise ValueError("reference_text is required when a reference voice is provided")
        return {
            "reference_audio_values": torch.zeros((1, 1, 4)),
            "reference_audio_lengths": torch.tensor([4]),
        }

    def fake_encode_audio(audio_values, audio_lengths):
        calls["encode_audio"] += 1
        return torch.arange(30, dtype=torch.long).reshape(1, 10, 3), torch.tensor([3])

    def fake_generate_audio(**kwargs):
        calls["generate_audio"].append(kwargs)
        return torch.zeros((1, 100)), torch.tensor([100]), None

    fake_model = types.SimpleNamespace(encode_audio=fake_encode_audio, generate_audio=fake_generate_audio)
    monkeypatch.setattr(audio8_tts, "_get_model", lambda: (fake_model, fake_processor))
    return calls


def test_reference_codes_path_none_without_a_fingerprintable_file(audio8_engine):
    assert audio8_engine._reference_codes_path("", "some transcript") is None
    assert audio8_engine._reference_codes_path("not-a-real-path.wav", "some transcript") is None


def test_reference_codes_path_none_without_a_transcript(audio8_engine, a_wav):
    # A fresh (uncached) reference can't be encoded without reference_text -
    # `ArkttsProcessor._prompt_segments` requires it whenever reference audio
    # is given (see generate_segment's docstring).
    assert audio8_engine._reference_codes_path(a_wav, "") is None


def test_reference_codes_path_computes_and_persists_on_first_call(audio8_engine, isolated_audio8_refs, a_wav, monkeypatch):
    calls = _make_fake_model_and_processor(monkeypatch)

    path = audio8_engine._reference_codes_path(a_wav, "A reference transcript.")

    assert path is not None
    assert os.path.commonpath([path, str(isolated_audio8_refs)]) == str(isolated_audio8_refs)
    assert calls["encode_audio"] == 1
    loaded = np.load(path)
    assert loaded.shape == (10, 3)
    assert loaded.dtype == np.int64


def test_reference_codes_path_reuses_cache_without_recomputing(audio8_engine, isolated_audio8_refs, a_wav, monkeypatch):
    calls = _make_fake_model_and_processor(monkeypatch)
    first = audio8_engine._reference_codes_path(a_wav, "A reference transcript.")
    assert calls["encode_audio"] == 1

    second = audio8_engine._reference_codes_path(a_wav, "A reference transcript.")
    assert second == first
    assert calls["encode_audio"] == 1  # not called again - served from disk


def test_generate_segment_passes_reference_codes_when_cache_enabled(audio8_engine, isolated_audio8_refs, a_wav, monkeypatch):
    calls = _make_fake_model_and_processor(monkeypatch)
    audio8_engine.cache_reference_codes = True

    audio8_engine.generate_segment("Hello.", a_wav, "A reference transcript.", 1.0, "English")

    # First call: the one-off probe encode. Second call: the real generation
    # call, which must use reference_codes now that the cache is populated.
    assert len(calls["processor"]) == 2
    gen_call = calls["processor"][-1]
    assert gen_call["reference_codes"] is not None
    assert gen_call["reference_audio"] is None
    assert gen_call["reference_text"] == "A reference transcript."


def test_generate_segment_uses_raw_reference_audio_when_cache_disabled(audio8_engine, isolated_audio8_refs, a_wav, monkeypatch):
    calls = _make_fake_model_and_processor(monkeypatch)
    audio8_engine.cache_reference_codes = False

    audio8_engine.generate_segment("Hello.", a_wav, "A reference transcript.", 1.0, "English")

    assert len(calls["processor"]) == 1  # no probe encode - never even fingerprinted
    assert calls["encode_audio"] == 0
    gen_call = calls["processor"][-1]
    assert gen_call["reference_audio"] == a_wav
    assert gen_call["reference_codes"] is None


def test_generate_segment_forwards_sampling_knob_defaults(audio8_engine, isolated_audio8_refs, a_wav, monkeypatch):
    calls = _make_fake_model_and_processor(monkeypatch)

    audio8_engine.generate_segment("Hello.", a_wav, "A reference transcript.", 1.0, "English")

    assert len(calls["generate_audio"]) == 1
    kwargs = calls["generate_audio"][0]
    assert kwargs["max_new_tokens"] == 1024
    assert kwargs["temperature"] == 0.8
    assert kwargs["top_p"] == 0.95
    assert kwargs["top_k"] == 50


def test_process_chunk_task_reads_sampling_knobs_from_config(audio8_engine, isolated_audio8_refs, isolated_dirs, a_wav, monkeypatch):
    Audio8ReferenceStore.save_reference("Dana", a_wav, "Dana's reference line.")
    calls = _make_fake_model_and_processor(monkeypatch)

    config = {
        "lang_code": "English", "voice": audio8_engine.resolve_voice_path("Dana"),
        "speed": 1.0, "filename": "out", "time_id": "1",
        "out_dir": str(isolated_dirs.out_dir), "format": "wav", "caching": False,
        "apply_fx": False, "max_new_tokens": 256, "temperature": 1.1, "top_p": 0.5, "top_k": 10,
    }
    audio8_engine.process_chunk_task((0, "Hello there.", config), None)

    assert audio8_engine.max_new_tokens == 256
    assert audio8_engine.temperature == 1.1
    assert audio8_engine.top_p == 0.5
    assert audio8_engine.top_k == 10
    kwargs = calls["generate_audio"][0]
    assert kwargs["max_new_tokens"] == 256
    assert kwargs["temperature"] == 1.1
    assert kwargs["top_p"] == 0.5
    assert kwargs["top_k"] == 10


def test_process_chunk_task_reads_cache_reference_codes_from_config(audio8_engine, isolated_audio8_refs, isolated_dirs, a_wav, monkeypatch):
    Audio8ReferenceStore.save_reference("Dana", a_wav, "Dana's reference line.")
    _fake_segment(monkeypatch, audio8_engine)
    assert audio8_engine.cache_reference_codes is True  # __init__ default

    config = {
        "lang_code": "English", "voice": audio8_engine.resolve_voice_path("Dana"),
        "speed": 1.0, "filename": "out", "time_id": "1",
        "out_dir": str(isolated_dirs.out_dir), "format": "wav", "caching": False,
        "apply_fx": False, "cache_reference_codes": False,
    }
    audio8_engine.process_chunk_task((0, "Hello there.", config), None)
    assert audio8_engine.cache_reference_codes is False


def test_cancel_sets_cancel_event(audio8_engine):
    assert not audio8_engine.cancel_event.is_set()
    audio8_engine.cancel()
    assert audio8_engine.cancel_event.is_set()
