"""Shared Audio8 inference for the dedicated renderer and public preview."""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import textwrap
from threading import Lock
from time import perf_counter
from zipfile import ZipFile

import platform
from tempfile import TemporaryDirectory
import gradio as gr
import numpy as np
import soundfile as sf
import torch
from gradio.processing_utils import save_file_to_cache
from transformers import AutoModel, AutoProcessor


MODEL = "Audio8/Audio8-TTS-Preview-0.6b"
REVISION = "20e519d6e2c485ea1544f95f1fcaa6de6712bfc2"
RATE = 44100
MAX_REFERENCE_SECONDS = 30
MAX_UPLOAD = 32 * 1024 * 1024
PROTOCOL = 3
DEFAULT_MAX_BATCH = 128
MAX_BATCH_LIMIT = 512


def has_sustained_high_band_noise(waveform):
    """Detect sustained treble bursts while allowing short sibilants."""
    frame_size = 2048
    window_frames = 20
    frames = len(waveform) // frame_size
    if frames < window_frames:
        return False
    blocks = np.asarray(waveform[:frames * frame_size]).reshape(frames, frame_size)
    spectrum = np.abs(np.fft.rfft(blocks * np.hanning(frame_size), axis=1)) ** 2
    total_power = np.maximum(spectrum.sum(axis=1), 1e-12)
    loud = np.mean(blocks ** 2, axis=1) > 1e-5
    window = np.ones(window_frames)
    # The 5–8 kHz screech can pass the upper-band check. Require stronger,
    # more sustained energy for the lower cutoff to distinguish speech.
    for cutoff, fraction, count in ((7950, 0.10, 10), (5000, 0.30, 14)):
        start = int(np.ceil(cutoff * frame_size / RATE))
        band = spectrum[:, start:].sum(axis=1) / total_power
        if np.any(np.convolve(loud & (band > fraction), window, mode="valid") >= count):
            return True
    return False
# Increment when publishing changes to the bundled runtime files.
DEPLOYMENT_REVISION = 7
RUNTIME_FILES = ("app.py", "audio8_worker.py", "requirements.txt")


def _deployment_fingerprint():
    root = Path(__file__).resolve().parent
    files = [(root / name).read_bytes().replace(b"\r\n", b"\n") for name in RUNTIME_FILES]
    return sha256(b"\0".join(files)).hexdigest()


def _sampling(settings):
    if not isinstance(settings, dict):
        raise gr.Error("Audio8 requires generation settings.")
    limits = {
        "max_new_tokens": (int, 1, 2048),
        "temperature": (float, 0.1, 2.0),
        "top_p": (float, 0.0, 1.0),
        "top_k": (int, 1, 200),
    }
    for key, (kind, minimum, maximum) in limits.items():
        value = settings.get(key)
        numeric = type(value) is int or (kind is float and type(value) is float)
        if not numeric or not minimum <= value <= maximum or (key == "top_p" and value == 0):
            raise gr.Error(f"Unsupported Audio8 setting: {key}.")
    fast = settings.get("fast_cuda_matmul", False)
    if type(fast) is not bool:
        raise gr.Error("Unsupported Audio8 setting: fast_cuda_matmul.")
    return {**{key: settings[key] for key in limits}, "fast_cuda_matmul": fast}


def add_audio8_endpoints(*, preview_only=False):
    try:
        max_batch = int(os.environ.get("NARRANEER_MAX_BATCH", str(DEFAULT_MAX_BATCH)))
    except ValueError:
        raise ValueError(f"NARRANEER_MAX_BATCH must be an integer from 1 to {MAX_BATCH_LIMIT}.") from None
    if not 1 <= max_batch <= MAX_BATCH_LIMIT:
        raise ValueError(f"NARRANEER_MAX_BATCH must be an integer from 1 to {MAX_BATCH_LIMIT}.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if preview_only and device != "cuda":
        raise RuntimeError("Narraneer Public Preview requires a dedicated CUDA GPU.")
    name = torch.cuda.get_device_name() if device == "cuda" else "CPU"
    print(f"Python {platform.python_version()}, PyTorch {torch.__version__}, CUDA available: "
          f"{torch.cuda.is_available()}, device: {name}", flush=True)
    if device == "cuda":
        # The codec uses convolutions. Matmul precision alone does not
        # disable TF32 on the separate cuDNN path.
        torch.backends.cudnn.allow_tf32 = False
        free, total = torch.cuda.mem_get_info()
        print(f"GPU memory free/total: {free // 2**20}/{total // 2**20} MiB", flush=True)
    else:
        print("WARNING: CUDA unavailable. Audio8 will run on CPU.", flush=True)
    # FP32 also supports pre-Ampere cards and the codec's CPU path.
    dtype = torch.float32
    print("Loading Audio8 model, processor and codec...", flush=True)
    auth = {"token": False} if preview_only else {}
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True, **auth)
    model = AutoModel.from_pretrained(
        MODEL, revision=REVISION, trust_remote_code=True, torch_dtype=dtype, **auth,
    ).to(device).eval()
    model.load_codec(device=device, dtype=dtype)
    model_lock = Lock()
    print("Audio8 ready.", flush=True)

    @torch.inference_mode()
    def encode(audio_values, audio_lengths):
        with model_lock:
            try:
                return encode_reference(audio_values, audio_lengths)
            finally:
                if device == "cuda":
                    torch.cuda.empty_cache()

    def encode_reference(audio_values, audio_lengths):
        start = perf_counter()
        if device == "cuda":
            torch.set_float32_matmul_precision("highest")
        codes, lengths = model.encode_audio(audio_values.to(device), audio_lengths.to(device))
        return codes[0, :, :int(lengths[0])].cpu().numpy(), perf_counter() - start

    def prepare_reference(path, text, state):
        if not path or not text or not text.strip() or len(text) > 16384:
            raise gr.Error("Audio8 needs a reference WAV and its transcript.")
        wav_path = Path(path)
        if wav_path.stat().st_size > MAX_UPLOAD:
            raise gr.Error("The Audio8 reference WAV exceeds 32 MiB.")
        key = sha256(wav_path.read_bytes() + text.encode()).hexdigest()
        references = dict(state or {})
        if key in references:
            return references, {"protocol": PROTOCOL, "reference_id": key, "gpu_seconds": 0.0}
        try:
            # The processor uses the same downmix and resampling as desktop Audio8.
            inputs = processor(text="Reference preparation.", reference_audio=path,
                               reference_text=text, return_tensors="pt")
        except (ValueError, OSError, RuntimeError) as exc:
            raise gr.Error("Audio8 could not read that reference WAV.") from exc
        if inputs.reference_audio_values.shape[-1] > RATE * MAX_REFERENCE_SECONDS:
            raise gr.Error(
                f"Audio8 voice references must be {MAX_REFERENCE_SECONDS} seconds or less. "
                "Use a shorter recording with its matching transcript."
            )
        frames = (inputs.reference_audio_values.shape[-1] + model.config.codec_frame_size - 1)
        frames //= model.config.codec_frame_size
        if frames + inputs.prefix_input_ids.shape[-1] + inputs.suffix_input_ids.shape[-1] >= model.config.max_seq_len:
            raise gr.Error("The Audio8 reference and transcript are too long for the model context.")
        codes, seconds = encode(inputs.reference_audio_values, inputs.reference_audio_lengths)
        if len(references) >= 8:
            references.pop(next(iter(references)))
        references[key] = (codes, text)
        return references, {"protocol": PROTOCOL, "reference_id": key, "gpu_seconds": seconds}

    @torch.inference_mode()
    def infer(inputs, options):
        # Gradio queue limits do not protect every invocation path. Keep
        # inference and cache cleanup in the same exclusive model section.
        with model_lock:
            try:
                return generate_audio(inputs, options)
            finally:
                for module in model.modules():
                    if getattr(module, "kv_cache", None) is not None:
                        module.kv_cache = None
                if device == "cuda":
                    torch.cuda.empty_cache()

    def generate_audio(inputs, options):
        start = perf_counter()
        sampling = dict(options)
        fast_matmul = sampling.pop("fast_cuda_matmul", False)
        if device == "cuda":
            torch.set_float32_matmul_precision("high" if fast_matmul else "highest")
        try:
            generated = model.generate(**inputs.to(device), **sampling, return_dict_in_generate=True)
        finally:
            if device == "cuda":
                torch.set_float32_matmul_precision("highest")
        waveforms, lengths = model.decode_audio(generated.codes)
        waveforms = waveforms.cpu().numpy()
        seconds = perf_counter() - start
        return waveforms, lengths.tolist(), generated.finished.tolist(), seconds, name

    def infer_pieces(pieces, codes, text, options, batch_sizes=None, *, retry_noise=True):
        """Keep the advertised batch limit high while adapting to actual VRAM."""
        inputs = processor(text=pieces, reference_codes=[codes] * len(pieces),
                           reference_text=text, return_tensors="pt")
        width = int((inputs.prefix_attention_mask.sum(1) + inputs.suffix_attention_mask.sum(1)).max())
        if width + codes.shape[-1] >= model.config.max_seq_len:
            raise gr.Error("Audio8 input exceeds the model context. Use shorter text segments or a shorter reference.")
        try:
            waveforms, lengths, finished, seconds, gpu = infer(inputs, options)
        except torch.cuda.OutOfMemoryError:
            if len(pieces) == 1:
                raise gr.Error("Audio8 GPU ran out of memory for one segment. Use shorter text or another GPU tier.") from None
        else:
            if batch_sizes is not None:
                batch_sizes.append(len(pieces))
            for piece, waveform, length, complete in zip(pieces, waveforms, lengths, finished, strict=True):
                if complete and has_sustained_high_band_noise(waveform[:length]):
                    if retry_noise:
                        for audio, samples, finished_retry, elapsed, retry_gpu in infer_pieces(
                            [piece], codes, text, {**options, "fast_cuda_matmul": False},
                            batch_sizes, retry_noise=False,
                        ):
                            yield audio, samples, finished_retry, elapsed + seconds / len(pieces), retry_gpu
                    else:
                        yield waveform, None, True, seconds / len(pieces), gpu
                    continue
                yield waveform, length, complete, seconds / len(pieces), gpu
            return

        # The exception traceback can retain CUDA tensors from the failed
        # call. Leave the handler before attempting either smaller batch.
        midpoint = len(pieces) // 2
        yield from infer_pieces(pieces[:midpoint], codes, text, options, batch_sizes, retry_noise=retry_noise)
        yield from infer_pieces(pieces[midpoint:], codes, text, options, batch_sizes, retry_noise=retry_noise)

    def render_preview(path, transcript, manuscript):
        references, prepared = prepare_reference(path, transcript, None)
        codes, reference_text = references[prepared["reference_id"]]
        segments = textwrap.wrap(" ".join(manuscript.split()), width=200)
        options = {"max_new_tokens": 300, "temperature": 0.8, "top_p": 0.95,
                   "top_k": 50, "fast_cuda_matmul": False}
        buffer = BytesIO()
        with sf.SoundFile(buffer, "w", RATE, 1, subtype="FLOAT", format="WAV") as output:
            for start in range(0, len(segments), max_batch):
                group = segments[start:start + max_batch]
                for waveform, length, complete, _, _ in infer_pieces(group, codes, reference_text, options):
                    if length is None:
                        raise gr.Error("Audio8 detected a noise burst after retrying the preview.")
                    if not complete or length == 0:
                        raise gr.Error("The preview was incomplete. Try a shorter passage.")
                    output.write(waveform[:length])
        return buffer.getvalue()

    if preview_only:
        return render_preview

    with gr.Group(visible=False):
        reference = gr.File(label="Reference WAV", file_types=[".wav"], visible=False)
        transcript = gr.Textbox(label="Reference transcript", visible=False)
        texts = gr.JSON(label="Ordered segment texts", visible=False)
        settings = gr.JSON(label="Sampling settings", visible=False)
        codes_state = gr.State(time_to_live=1800)
        reference_id = gr.Textbox(label="Prepared reference ID", visible=False)
        info = gr.JSON(visible=False)
        files = gr.File(visible=False)
        prepared = gr.Button("Prepare reference", visible=False)
        render = gr.Button("Render segments", visible=False)
        health = gr.Button("Audio8 status", visible=False)
        health_info = gr.Textbox(visible=False)

    def render_batch(pieces, settings_value, key, state, *, scratch=None):
        if state is None or key not in state:
            raise gr.Error("AUDIO8_REFERENCE_EXPIRED: prepare the Audio8 reference again.")
        if (not isinstance(pieces, list) or not 1 <= len(pieces) <= max_batch
                or any(not isinstance(piece, str) or not piece.strip() or len(piece) > 8192 for piece in pieces)):
            raise gr.Error(f"Audio8 needs between 1 and {max_batch} nonempty text segments.")
        options = _sampling(settings_value)
        codes, text = state[key]
        items = []
        batch_sizes = []
        wav_index = 0
        seconds = 0.0
        with TemporaryDirectory(prefix="audio8-batch-") as directory:
            archive = Path(directory) / "audio8.zip"
            with ZipFile(archive, "w") as bundle:
                for waveform, length, complete, elapsed, gpu in infer_pieces(pieces, codes, text, options, batch_sizes):
                    seconds += elapsed
                    if length is None:
                        items.append({"error": "audio_artifact"})
                        continue
                    if not complete or length == 0:
                        items.append({"error": "token_limit" if not complete else "empty_audio"})
                        continue
                    wav = BytesIO()
                    sf.write(wav, waveform[:length], RATE, format="WAV", subtype="FLOAT")
                    bundle.writestr(f"{wav_index}.wav", wav.getvalue())
                    items.append({"wav_index": wav_index, "samples": length})
                    wav_index += 1
            path = save_file_to_cache(str(archive), scratch or files.GRADIO_CACHE) if wav_index else None
        return path, {"protocol": PROTOCOL, "model_revision": REVISION,
                      "gpu": gpu, "gpu_seconds": seconds, "items": items, "gpu_batch_sizes": batch_sizes}

    def render_chapter(path, transcript_text, chapter, batch_size, tokens, temperature, top_p, top_k,
                       fast_matmul,
                       progress=gr.Progress()):
        pieces = [piece for paragraph in (chapter or "").splitlines()
                  for piece in textwrap.wrap(paragraph, width=350)]
        if not pieces:
            raise gr.Error("Audio8 needs chapter text.")
        options = dict(max_new_tokens=int(tokens), temperature=temperature, top_p=top_p, top_k=int(top_k),
                       fast_cuda_matmul=bool(fast_matmul))
        batch_size = max(1, min(int(batch_size), max_batch))
        references, prepared_info = prepare_reference(path, transcript_text, None)
        key = prepared_info["reference_id"]
        with TemporaryDirectory(prefix="audio8-chapter-") as directory:
            root = Path(directory)
            final = root / "chapter.wav"
            total_samples = 0
            with sf.SoundFile(final, "w", RATE, 1, subtype="FLOAT", format="RF64") as output:
                for start in range(0, len(pieces), batch_size):
                    group = pieces[start:start + batch_size]
                    progress((start, len(pieces)), desc=f"Rendering segments {start + 1}–{start + len(group)}")
                    try:
                        archive, metadata = render_batch(group, options, key, references, scratch=root)
                    except (gr.Error, RuntimeError) as error:
                        detail = str(error) if isinstance(error, gr.Error) else "Audio8 inference failed."
                        raise gr.Error(f"Segments {start + 1}–{start + len(group)} failed. {detail}") from None
                    if not archive:
                        raise gr.Error("Audio8 produced no audio for this batch. Try shorter text or more tokens.")
                    with ZipFile(archive) as bundle:
                        for offset, item in enumerate(metadata["items"]):
                            if "error" in item:
                                raise gr.Error(f"Segment {start + offset + 1}: {item['error']}. "
                                               "Try shorter text or more tokens.")
                            with sf.SoundFile(BytesIO(bundle.read(f"{item['wav_index']}.wav"))) as audio:
                                for block in audio.blocks(blocksize=65536, dtype="float32"):
                                    output.write(block)
                                    total_samples += len(block)
                    Path(archive).unlink()
            progress(1, desc="Chapter ready")
            path = save_file_to_cache(str(final), chapter_file.GRADIO_CACHE)
            return path, (f"**Chapter ready** · {len(pieces)} segments · "
                          f"{total_samples / RATE / 60:.1f} minutes of audio · 44.1 kHz WAV")

    with gr.Tab("Create audiobook"):
        gr.Markdown(f"**Active renderer:** {name} · **Space limit:** {max_batch} segments per request · "
                    "**Output:** 44.1 kHz WAV")
        gr.Markdown("### 01 / Capture your voice\nUpload a clear WAV of up to 30 seconds and paste the exact words spoken in it.")
        with gr.Row():
            chapter_ref = gr.File(label="Voice reference · WAV", file_types=[".wav"])
            chapter_transcript = gr.Textbox(label="What you said in the recording", lines=4,
                                            placeholder="Paste the exact spoken transcript…")
        gr.Markdown("### 02 / Add your chapter\nPaste prose below. Narraneer divides it into speech-sized segments in reading order.")
        chapter_text = gr.Textbox(label="Chapter manuscript", lines=14,
                                  placeholder="Paste a chapter or passage here…", elem_id="chapter-manuscript")
        with gr.Accordion("Rendering controls", open=True):
            batch_control = gr.Slider(1, max_batch, value=min(DEFAULT_MAX_BATCH, max_batch), step=1,
                                      label="Segments per GPU batch",
                                      info="Default 128, subject to the Space limit. The worker splits a batch if VRAM is full.")
            with gr.Row():
                max_tokens = gr.Slider(1, 2048, value=1024, step=1, label="Max new tokens")
                temperature = gr.Slider(0.1, 2.0, value=0.8, label="Temperature")
            with gr.Row():
                top_p = gr.Slider(0.01, 1.0, value=0.95, label="Top P")
                top_k = gr.Slider(1, 200, value=50, step=1, label="Top K")
            fast_matmul = gr.Checkbox(value=False, label="Fast CUDA matrix operations",
                                      info="Faster on supported GPUs; disable to compare full float32 precision.")
        render_button = gr.Button("Render chapter", variant="primary", elem_id="render-chapter")
        chapter_status = gr.Markdown("Ready to render. Your chapter stays in your private Space.")
        chapter_file = gr.File(label="Download chapter · 44.1 kHz WAV")
        render_button.click(
            render_chapter,
            [chapter_ref, chapter_transcript, chapter_text, batch_control, max_tokens,
             temperature, top_p, top_k, fast_matmul],
            [chapter_file, chapter_status], api_name="audio8_chapter",
            concurrency_id="audio8", concurrency_limit=1,
        )

    deployment = _deployment_fingerprint()

    def status():
        return json.dumps({"protocol": PROTOCOL, "model_revision": REVISION,
                           "deployment": deployment,
                           "sample_rate": RATE, "max_batch": max_batch})

    prepared.click(prepare_reference, [reference, transcript, codes_state], [codes_state, info],
                   api_name="audio8_reference", concurrency_id="audio8", concurrency_limit=1)
    render.click(render_batch, [texts, settings, reference_id, codes_state], [files, info],
                 api_name="audio8_render", concurrency_id="audio8", concurrency_limit=1)
    health.click(status, None, health_info, api_name="audio8_status", queue=False)
