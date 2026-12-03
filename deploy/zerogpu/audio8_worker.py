"""Audio8 endpoints for the private Gradio ZeroGPU renderer."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import spaces
import gradio as gr
import soundfile as sf
import torch
from gradio.processing_utils import save_bytes_to_cache
from transformers import AutoModel, AutoProcessor


MODEL = "Edge0/Audio8-TTS-Preview-0.6b"
REVISION = "20e519d6e2c485ea1544f95f1fcaa6de6712bfc2"
RATE = 44100
MAX_REFERENCE_SECONDS = 30
MAX_UPLOAD = 32 * 1024 * 1024
MAX_BATCH = 16
PROTOCOL = 3
# Increment when publishing changes to the bundled runtime files.
DEPLOYMENT_REVISION = 4
RUNTIME_FILES = ("app.py", "audio8_worker.py", "requirements.txt", "packages.txt")


def _deployment_fingerprint():
    root = Path(__file__).resolve().parent
    files = [(root / name).read_bytes().replace(b"\r\n", b"\n") for name in RUNTIME_FILES]
    return sha256(b"\0".join(files)).hexdigest()


def _render_duration(inputs, options):
    # Short clip batches should not wait for a 60-second scheduling slot.
    longest = int(inputs.suffix_attention_mask.sum(dim=-1).max())
    frames = min(options["max_new_tokens"], 64 + 12 * longest)
    extra = max(0, inputs.suffix_attention_mask.shape[0] - 8)
    return max(15, min(60, round(8 + 0.075 * frames + 0.5 * extra)))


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
    return {key: settings[key] for key in limits}


def add_audio8_endpoints():
    # ZeroGPU initializes CUDA storage at module startup. The codec is stored
    # outside the model's nn.Module tree and must be placed on CUDA separately.
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        MODEL, revision=REVISION, trust_remote_code=True, torch_dtype=torch.float32,
    ).to("cuda").eval()
    model.load_codec(device="cuda", dtype=torch.float32)

    with gr.Tab("Audio8 voice cloning"):
        gr.Markdown("Voice-clone rendering for Narraneer. Use the API from the desktop editor.")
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

    @spaces.GPU(duration=30)
    def encode(audio_values, audio_lengths):
        try:
            return encode_reference(audio_values, audio_lengths)
        finally:
            torch.cuda.empty_cache()

    def encode_reference(audio_values, audio_lengths):
        start = perf_counter()
        codes, lengths = model.encode_audio(audio_values.to("cuda"), audio_lengths.to("cuda"))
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

    @spaces.GPU(duration=_render_duration)
    def infer(inputs, options):
        try:
            return generate_audio(inputs, options)
        finally:
            # Release the batch's KV tensors while keeping the weights loaded.
            for module in model.modules():
                if getattr(module, "kv_cache", None) is not None:
                    module.kv_cache = None
            torch.cuda.empty_cache()

    def generate_audio(inputs, options):
        start = perf_counter()
        generated = model.generate(**inputs.to("cuda"), **options, return_dict_in_generate=True)
        waveforms, lengths = model.decode_audio(generated.codes)
        waveforms = waveforms.cpu().numpy()
        seconds = perf_counter() - start
        return waveforms, lengths.tolist(), generated.finished.tolist(), seconds, torch.cuda.get_device_name()

    def render_batch(pieces, settings_value, key, state):
        if state is None or key not in state:
            raise gr.Error("AUDIO8_REFERENCE_EXPIRED: prepare the Audio8 reference again.")
        if (not isinstance(pieces, list) or not 1 <= len(pieces) <= MAX_BATCH
                or any(not isinstance(piece, str) or not piece.strip() or len(piece) > 8192 for piece in pieces)):
            raise gr.Error(f"Audio8 needs between 1 and {MAX_BATCH} nonempty text segments.")
        options = _sampling(settings_value)
        codes, text = state[key]
        inputs = processor(text=pieces, reference_codes=[codes] * len(pieces),
                           reference_text=text, return_tensors="pt")
        width = int((inputs.prefix_attention_mask.sum(1) + inputs.suffix_attention_mask.sum(1)).max())
        if width + codes.shape[-1] >= model.config.max_seq_len:
            raise gr.Error("Audio8 input exceeds the model context. Use shorter text segments or a shorter reference.")
        waveforms, lengths, finished, seconds, gpu = infer(inputs, options)

        archive = BytesIO()
        wav_index = 0
        items = []
        with ZipFile(archive, "w") as bundle:
            for waveform, length, complete in zip(waveforms, lengths, finished):
                if not complete or length == 0:
                    items.append({"error": "token_limit" if not complete else "empty_audio"})
                    continue
                wav = BytesIO()
                sf.write(wav, waveform[:length], RATE, format="WAV", subtype="FLOAT")
                items.append({"wav_index": wav_index, "samples": length})
                bundle.writestr(f"{wav_index}.wav", wav.getvalue())
                wav_index += 1
        # Gradio downloads a File per transport request. Bundle the individual
        # WAVs so the batch needs only one download.
        path = save_bytes_to_cache(archive.getvalue(), "audio8.zip", files.GRADIO_CACHE) if wav_index else None
        return path, {"protocol": PROTOCOL, "model_revision": REVISION,
                      "gpu": gpu, "gpu_seconds": seconds, "items": items}

    deployment = _deployment_fingerprint()

    def status():
        return json.dumps({"protocol": PROTOCOL, "model_revision": REVISION,
                           "deployment": deployment,
                           "sample_rate": RATE, "max_batch": MAX_BATCH})

    prepared.click(prepare_reference, [reference, transcript, codes_state], [codes_state, info],
                   api_name="audio8_reference", concurrency_id="audio8", concurrency_limit=1)
    render.click(render_batch, [texts, settings, reference_id, codes_state], [files, info],
                 api_name="audio8_render", concurrency_id="audio8", concurrency_limit=1)
    health.click(status, None, health_info, api_name="audio8_status", queue=False)
