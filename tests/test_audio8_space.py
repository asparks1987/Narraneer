import asyncio
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module
from io import BytesIO
import json
from pathlib import Path
import threading
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest
import soundfile as sf

from kokoro_hf.engines import audio8_tts
from kokoro_hf.engines.audio8_hf import Audio8SpaceError, Audio8SpaceRun, MODEL_REVISION, PROTOCOL, checked_space


OPTIONS = dict(max_new_tokens=1024, temperature=0.8, top_p=0.95, top_k=50)


@pytest.mark.parametrize("hardware", ["t4-small", "t4-medium", "l4x1", "a100-large", "zero-a10g"])
def test_space_preflight_requires_private_supported_hardware(hardware):
    metadata = {"private": True, "sdk": "gradio", "subdomain": "me-kokorohf-render",
                "runtime": {"stage": "RUNNING", "hardware": {"current": hardware}}}

    def get(url):
        return {"name": "me"} if url.endswith("/whoami-v2") else metadata

    assert checked_space(get) == ("me/narraneer-render", "https://me-kokorohf-render.hf.space")
    metadata["private"] = False
    with pytest.raises(Audio8SpaceError, match="private Gradio Space"):
        checked_space(get)


@pytest.mark.parametrize(("limit", "expected_sizes"), [(16, [16, 16, 8]), (64, [32, 8])])
def test_space_negotiates_batch_limit_before_sending_requests(tmp_path, monkeypatch, limit, expected_sizes):
    import gradio_client
    import httpx
    from kokoro_hf.engines import audio8_hf

    voice = tmp_path / "ref.wav"
    sf.write(voice, np.ones(100, dtype=np.float32), 44100)
    monkeypatch.setattr(audio8_hf, "checked_space",
                        lambda *_: ("me/kokorohf-render", "https://me-kokorohf-render.hf.space"))
    health = {"protocol": PROTOCOL, "model_revision": MODEL_REVISION, "sample_rate": 44100,
              "max_batch": limit, "deployment": "independently-deployed-worker"}
    monkeypatch.setattr(httpx, "post", lambda url, **_: httpx.Response(
        200, request=httpx.Request("POST", url), json={"data": [json.dumps(health)]}))
    monkeypatch.setattr(gradio_client, "Client", lambda *_, **__: SimpleNamespace(close=lambda: None))
    statuses, sent = [], []
    texts = [f"Segment {index}" for index in range(40)]

    def render_request(batch):
        pieces = [item.text for item in batch]
        sent.append(pieces)
        return pieces

    with Audio8SpaceRun(threading.Event(), batch_size=32, token="test", repo="me/kokorohf-render",
                        on_status=lambda message, *_: statuses.append(message)) as run:
        monkeypatch.setattr(run.cancel, "wait", lambda _: False)
        monkeypatch.setattr(run, "_render_request", render_request)
        assert list(run.render(texts, str(voice), "Reference transcript.", OPTIONS)) == texts
        assert run.batch_size == min(32, limit)
    assert [len(request) for request in sent] == expected_sizes
    assert ("limits batches" in statuses[-1]) is (limit < 32)


def test_space_rejects_long_references_before_connecting(tmp_path, monkeypatch):
    voice = tmp_path / "long.wav"
    sf.write(voice, np.zeros(8000 * 31, dtype=np.float32), 8000)
    with Audio8SpaceRun(threading.Event()) as run:
        monkeypatch.setattr(run, "_connect", lambda: pytest.fail("connected before checking the reference"))
        with pytest.raises(Audio8SpaceError, match="31.0 seconds"):
            list(run.render(["Test."], str(voice), "Reference transcript.", OPTIONS))


def test_space_coalesces_clips_and_checks_response(tmp_path, monkeypatch):
    voice = tmp_path / "ref.wav"
    sf.write(voice, np.ones(100, dtype=np.float32), 44100)
    calls = []
    pending = threading.Barrier(2)

    with Audio8SpaceRun(threading.Event(), batch_size=2) as run:
        monkeypatch.setattr(run, "_connect", lambda: setattr(run, "_client", object()))

        def call(endpoint, *args):
            calls.append((endpoint, args))
            if endpoint == "/audio8_reference":
                return {"protocol": PROTOCOL, "reference_id": "ref-1", "gpu_seconds": 0.1}
            texts, options, reference = args
            assert options == OPTIONS and reference == "ref-1"
            path = Path(run._downloads.name) / "audio8.zip"
            with ZipFile(path, "w") as bundle:
                for i, piece in enumerate(texts):
                    wav = BytesIO()
                    sf.write(wav, np.ones(len(piece), dtype=np.float32), 44100, format="WAV", subtype="FLOAT")
                    bundle.writestr(f"{i}.wav", wav.getvalue())
            return str(path), {"protocol": PROTOCOL, "model_revision": MODEL_REVISION, "gpu": "test GPU",
                               "gpu_seconds": 0.5, "items": [{"wav_index": i, "samples": len(piece)}
                                                            for i, piece in enumerate(texts)]}

        monkeypatch.setattr(run, "_call", call)

        def render(piece):
            pending.wait()
            return list(run.render([piece], str(voice), "Reference transcript.", OPTIONS))[0]

        with ThreadPoolExecutor(2) as pool:
            assert [len(a) for a in pool.map(render, ["First", "Second"])] == [5, 6]
        assert [len(a) for a in run.render(["Third"], str(voice), "Reference transcript.", OPTIONS)] == [5]
        assert [endpoint for endpoint, _ in calls] == ["/audio8_reference", "/audio8_render", "/audio8_render"]
        assert len(calls[1][1][0]) == 2
        assert run.gpu_seconds == pytest.approx(1.1)
        assert not list(Path(run._downloads.name).glob("*.zip"))
        run._client = None


def test_interrupted_space_clip_resumes_without_loading_local_model(tmp_path, monkeypatch):
    def fail_local(*_args, **_kwargs):
        pytest.fail("dedicated GPU should never load the local model")

    monkeypatch.setattr(audio8_tts, "_get_model", fail_local)
    monkeypatch.setattr(audio8_tts, "AUDIO8_REFS_DIR", str(tmp_path / "refs"))
    engine = audio8_tts.Audio8Engine()
    ref_dir = tmp_path / "engines" / "audio8" / "refs"
    ref_dir.mkdir(parents=True)
    voice = ref_dir / "my-project-voice.wav"
    sf.write(voice, np.ones(100, dtype=np.float32), 44100)
    voice.with_suffix(".txt").write_text("Project reference.", encoding="utf-8")
    out = tmp_path / "out"
    config = dict(voice=voice.stem, lang_code="English", engine_id="audio8", render_location="space",
                  space_batch_size=1, project_dir=str(tmp_path), out_dir=str(out), format="wav",
                  segment_naming="cache_key", segment_target_words=5)
    text = "The first sentence contains words. The second sentence contains more words."
    attempted = []
    interrupt = True

    def render_batch(self, batch):
        assert batch[0].voice == str(voice)
        assert batch[0].transcript == "Project reference."
        attempted.extend(item.text for item in batch)
        if interrupt and len(attempted) == 2:
            raise Audio8SpaceError("Synthetic connection failure")
        return [np.ones(200, np.float32) for _ in batch]

    monkeypatch.setattr(Audio8SpaceRun, "_render_batch", render_batch)
    try:
        assert asyncio.run(engine.init_pipeline_async("English", "cuda"))
        with pytest.raises(Audio8SpaceError, match="Synthetic connection failure"):
            asyncio.run(engine.generate_clip_audio((0, text, config)))
        assert len(list(out.glob("*.wav"))) == 1
        assert not list(out.glob("*.reserved"))
        first, missing = attempted
        interrupt = False
        results = asyncio.run(engine.generate_clip_audio((0, text, config)))
        assert attempted == [first, missing, missing]
        assert [part["text"] for part in results] == [first, missing]
        assert all(sf.info(part["path"]).samplerate == 44100 for part in results)
    finally:
        engine.worker.stop()


def test_desktop_space_batch_can_fill_past_the_asyncio_thread_limit(tmp_path, monkeypatch):
    engine = audio8_tts.Audio8Engine()
    refs = tmp_path / "engines" / "audio8" / "refs"
    refs.mkdir(parents=True)
    voice = refs / "reference.wav"
    sf.write(voice, np.ones(100, dtype=np.float32), 44100)
    voice.with_suffix(".txt").write_text("Test reference.", encoding="utf-8")
    config = dict(voice=voice.stem, lang_code="English", engine_id="audio8",
                  render_location="space", space_batch_size=128, project_dir=str(tmp_path),
                  out_dir=str(tmp_path / "out"), format="wav", segment_naming="cache_key")
    sizes = []

    def render_batch(self, batch):
        sizes.append(len(batch))
        return [np.ones(200, np.float32) for _ in batch]

    monkeypatch.setattr(Audio8SpaceRun, "_render_batch", render_batch)

    async def render():
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=4))
        clips = [(str(i), f"Test segment {i}.", config) for i in range(130)]
        return await engine.generate_dirty_clips(clips)

    try:
        assert all(result["success"] for result in asyncio.run(render()))
        assert sizes == [128, 2]
    finally:
        engine.worker.stop()


def test_hidden_worker_error_reduces_batch_without_skipping_segments(monkeypatch):
    from kokoro_hf.engines.audio8_hf import _WorkerBatchFailed

    attempts = []

    def render(batch):
        attempts.append(len(batch))
        if len(batch) > 16:
            raise _WorkerBatchFailed("Space worker failed")
        return batch

    with Audio8SpaceRun(threading.Event(), batch_size=32) as run:
        run._client = object()
        monkeypatch.setattr(run, "_render_request", render)
        assert run._render_batch(list(range(50))) == list(range(50))
        assert attempts == [32, 16, 16, 16, 2]
        assert run.batch_size == 16


def test_space_job_retries_temporary_failures(monkeypatch):
    import httpx

    delays, statuses = [], []
    cancel = threading.Event()
    monkeypatch.setattr(cancel, "wait", delays.append)
    outcomes = iter([httpx.ReadTimeout("slow"), ValueError("Server stopped."), "rendered"])

    def submit(*_):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    with Audio8SpaceRun(cancel, on_status=lambda message, _: statuses.append(message)) as run:
        monkeypatch.setattr(run, "_submit_job", submit)
        assert run._call("/audio8_render") == "rendered"
    assert delays == [1, 2]
    assert statuses[-1].startswith("Connected")


@pytest.mark.parametrize("status,attempts", [(503, 7), (403, 1)])
def test_space_job_distinguishes_temporary_http_errors(monkeypatch, status, attempts):
    import httpx

    calls = []
    cancel = threading.Event()
    monkeypatch.setattr(cancel, "wait", lambda _: False)

    def submit(endpoint):
        calls.append(endpoint)
        httpx.Response(status, request=httpx.Request("POST", "https://test.hf.space")).raise_for_status()

    with Audio8SpaceRun(cancel) as run:
        monkeypatch.setattr(run, "_submit_job", submit)
        error = Audio8SpaceError if status == 503 else httpx.HTTPStatusError
        with pytest.raises(error):
            run._call("/audio8_reference")
    assert len(calls) == attempts


def test_space_poll_cancels_pending_job():
    cancel = threading.Event()
    cancelled = []

    class PendingJob:
        def done(self):
            cancel.set()
            return False

        def cancel(self):
            cancelled.append(True)

    class Client:
        def submit(self, *args, **kwargs):
            return PendingJob()

        def close(self):
            pass

    with Audio8SpaceRun(cancel) as run:
        run._client = Client()
        with pytest.raises(Audio8SpaceError, match="cancelled"):
            run._call("/audio8_render")
    assert cancelled == [True]


def test_worker_gradio_contract(tmp_path, monkeypatch):
    gr = pytest.importorskip("gradio")
    import torch
    from gradio.state_holder import SessionState

    monkeypatch.setenv("NARRANEER_MAX_BATCH", "32")
    worker = import_module("deploy.space.audio8_worker")
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test GPU")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (8 * 2**30, 16 * 2**30))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    class Inputs(dict):
        __getattr__ = dict.__getitem__

        def to(self, device):
            return self

    class Audio:
        shape = (1, 1, 2048)

        def to(self, device):
            return self

    calls = {"load": 0, "generate": 0}

    class Model:
        config = SimpleNamespace(codec_frame_size=2048, max_seq_len=2048)

        def to(self, device):
            return self

        def eval(self):
            return self

        def load_codec(self, **kwargs):
            pass

        def modules(self):
            return ()

        def encode_audio(self, audio, lengths):
            return torch.zeros((1, 10, 1), dtype=torch.long), torch.tensor([1])

        def generate(self, **kwargs):
            calls["generate"] += 1
            count = kwargs["prefix_input_ids"].shape[0]
            return SimpleNamespace(codes=count, finished=torch.tensor([True] + [False] * (count - 1)))

        def decode_audio(self, codes):
            return torch.ones((codes, 24), dtype=torch.float32), torch.full((codes,), 24)

    def processor(text, **kwargs):
        mask = torch.ones((len(text) if isinstance(text, list) else 1, 2), dtype=torch.long)
        return Inputs(prefix_input_ids=mask, suffix_input_ids=mask,
                      prefix_attention_mask=mask, suffix_attention_mask=mask,
                      reference_audio_values=Audio(), reference_audio_lengths=Audio())

    def load_model(*args, **kwargs):
        calls["load"] += 1
        return Model()

    monkeypatch.setattr(worker, "AutoModel", SimpleNamespace(from_pretrained=load_model))
    monkeypatch.setattr(worker, "AutoProcessor", SimpleNamespace(from_pretrained=lambda *a, **k: processor))
    voice = tmp_path / "synthetic.wav"
    sf.write(voice, np.ones(100, dtype=np.float32), 24000)
    with gr.Blocks(analytics_enabled=False) as demo:
        worker.add_audio8_endpoints()

    functions = {fn.api_name: fn for fn in demo.fns.values()}
    state = SessionState(demo)

    async def check():
        health = await demo.process_api(functions["audio8_status"], [], state=state)
        status = json.loads(health["data"][0])
        assert status["model_revision"] == MODEL_REVISION and status["protocol"] == PROTOCOL
        assert status["max_batch"] == 32
        ref_input = {"path": str(voice), "meta": {"_type": "gradio.FileData"}}
        prepared = await demo.process_api(functions["audio8_reference"], [ref_input, "Synthetic voice.", None],
                                          state=state)
        assert prepared["data"][0] is None
        ref_id = prepared["data"][1].model_dump()["reference_id"]
        args = [["One.", "Two."], OPTIONS, ref_id, None]
        result = await demo.process_api(functions["audio8_render"], args, state=state)
        file, info = result["data"]
        assert info.model_dump()["items"] == [{"samples": 24, "wav_index": 0}, {"error": "token_limit"}]
        with ZipFile(file["path"]) as bundle:
            assert bundle.namelist() == ["0.wav"]
            assert sf.info(BytesIO(bundle.read("0.wav"))).samplerate == 44100
        larger_batch = [["Piece."] * 32, OPTIONS, ref_id, None]
        larger_result = await demo.process_api(functions["audio8_render"], larger_batch, state=state)
        assert len(larger_result["data"][1].model_dump()["items"]) == 32
        original_generate = Model.generate

        def oom_for_large_batches(self, **kwargs):
            if kwargs["prefix_input_ids"].shape[0] > 2:
                raise torch.cuda.OutOfMemoryError("synthetic VRAM limit")
            return original_generate(self, **kwargs)

        monkeypatch.setattr(Model, "generate", oom_for_large_batches)
        split_result = await demo.process_api(
            functions["audio8_render"], [["Piece."] * 4, OPTIONS, ref_id, None], state=state,
        )
        split_info = split_result["data"][1].model_dump()
        assert len(split_info["items"]) == 4
        assert split_info["gpu_batch_sizes"] == [2, 2]
        monkeypatch.setattr(Model, "generate", original_generate)
        original_decode = Model.decode_audio
        decode_counts = []
        samples = 44100
        tone = 0.1 * torch.sin(2 * torch.pi * 6500 * torch.arange(samples) / 44100)

        def noisy_then_clean(self, codes):
            decode_counts.append(codes)
            if len(decode_counts) == 1:
                return torch.stack((tone, torch.zeros_like(tone))), torch.full((codes,), samples)
            return original_decode(self, codes)

        monkeypatch.setattr(Model, "decode_audio", noisy_then_clean)
        recovered = await demo.process_api(functions["audio8_render"], args, state=state)
        assert decode_counts == [2, 1]
        assert recovered["data"][1].model_dump()["items"] == [
            {"wav_index": 0, "samples": 24}, {"error": "token_limit"},
        ]
        monkeypatch.setattr(Model, "decode_audio", lambda self, codes: (
            tone.repeat(codes, 1), torch.full((codes,), samples),
        ))
        persistent = await demo.process_api(
            functions["audio8_render"], [["Persistent noise."], OPTIONS, ref_id, None], state=state,
        )
        assert persistent["data"][1].model_dump()["items"] == [{"error": "audio_artifact"}]
        monkeypatch.setattr(Model, "decode_audio", original_decode)
        with pytest.raises(gr.Error, match="between 1 and 32"):
            await demo.process_api(functions["audio8_render"],
                                   [["Piece."] * 33, OPTIONS, ref_id, None], state=state)
        with pytest.raises(gr.Error, match="AUDIO8_REFERENCE_EXPIRED"):
            await demo.process_api(functions["audio8_render"], args, state=SessionState(demo))

    asyncio.run(check())

    # A default dedicated Space advertises 128, even when this test's first
    # worker instance was explicitly limited to 32 through the old variable.
    monkeypatch.delenv("NARRANEER_MAX_BATCH")
    with gr.Blocks(analytics_enabled=False) as default_demo:
        worker.add_audio8_endpoints()
    default_status = next(fn.fn for fn in default_demo.fns.values() if fn.api_name == "audio8_status")
    assert json.loads(default_status())["max_batch"] == 128
    batch_sliders = [component for component in default_demo.get_config_file()["components"]
                     if component["props"].get("label") == "Segments per GPU batch"]
    assert len(batch_sliders) == 1 and batch_sliders[0]["props"]["value"] == 128

    from urllib.parse import quote

    from fastapi.testclient import TestClient
    from gradio.routes import App

    progress = []
    chapter = functions["audio8_chapter"].fn
    args = (str(voice), "Synthetic voice.", "First paragraph.\nSecond paragraph.", 1, 512, .8, .95, 50, True)
    path, summary = chapter(*args, progress=lambda value, **_: progress.append(value))
    assert "2 segments" in summary
    functions["audio8_chapter"].outputs[0].temp_files.add(path)
    with TestClient(App.create_app(demo)) as client:
        response = client.get(f"/gradio_api/file={quote(path, safe='')}")
    assert response.status_code == 200
    assert sf.info(BytesIO(response.content)).frames == 48
    assert progress == [(0, 2), (1, 2), 1]
    assert calls["load"] == 2

    def complete_batch(self, **kwargs):
        calls["generate"] += 1
        count = kwargs["prefix_input_ids"].shape[0]
        return SimpleNamespace(codes=count, finished=torch.ones(count, dtype=torch.bool))

    monkeypatch.setattr(Model, "generate", complete_batch)
    before = calls["generate"]
    grouped_args = args[:3] + (2,) + args[4:]
    grouped_path, grouped_summary = chapter(*grouped_args, progress=lambda *_args, **_kwargs: None)
    assert sf.info(grouped_path).frames == 48
    assert "2 segments" in grouped_summary
    assert calls["generate"] == before + 1

    def fail(*args, **kwargs):
        calls["generate"] += 1
        raise RuntimeError("Synthetic inference failure")

    monkeypatch.setattr(Model, "generate", fail)
    before = calls["generate"]
    with pytest.raises(gr.Error, match="Segments 1–1 failed"):
        chapter(*args, progress=lambda *_args, **_kwargs: None)
    assert calls["generate"] == before + 1
