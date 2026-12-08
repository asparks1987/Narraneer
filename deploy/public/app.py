"""Anonymous short previews with request-local voice data."""
import asyncio
import base64
import binascii
from contextlib import asynccontextmanager
from io import BytesIO
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from fastapi import FastAPI, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool
import soundfile as sf


MAX_REFERENCE_BYTES = 12 * 1024 * 1024
MAX_BODY_BYTES = 4 * ((MAX_REFERENCE_BYTES + 2) // 3) + 8192
MAX_TEXT = 400
MAX_TRANSCRIPT = 1200
MAX_VISITORS = 3
SAMPLE_TEXT = "The morning mist lifted slowly. By the river, the first boats were already moving."
SAMPLE_VOICES = {"sample-one": "en-us", "sample-two": "en-gb"}
PAGE = Path(__file__).with_name("index.html")


def load_renderer():
    from deploy.space.audio8_worker import add_audio8_endpoints

    return add_audio8_endpoints(preview_only=True)


async def read_payload(request):
    if request.headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        raise HTTPException(415, "Send the preview as JSON.")
    body = bytearray()
    try:
        async with asyncio.timeout(15):
            async for chunk in request.stream():
                if len(body) + len(chunk) > MAX_BODY_BYTES:
                    raise HTTPException(413, "The reference upload is too large.")
                body.extend(chunk)
        payload = json.loads(body)
    except TimeoutError:
        raise HTTPException(408, "The reference upload took too long.") from None
    except (UnicodeError, ValueError, RecursionError):
        raise HTTPException(400, "Invalid preview request.") from None
    if not isinstance(payload, dict):
        raise HTTPException(400, "Invalid preview request.")
    return payload


def render_request(renderer, payload):
    text = payload.get("text")
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_TEXT:
        raise HTTPException(400, f"Enter between 1 and {MAX_TEXT} characters of narration.")
    voice = payload.get("voice")
    if not isinstance(voice, str) or voice not in (*SAMPLE_VOICES, "upload"):
        raise HTTPException(400, "Choose a sample voice or upload a reference.")

    with TemporaryDirectory(prefix="narraneer-preview-") as directory:
        reference = Path(directory) / "reference.wav"
        if voice == "upload":
            transcript = payload.get("transcript")
            if payload.get("permission") is not True:
                raise HTTPException(400, "Confirm that you have permission to use this voice.")
            if not isinstance(transcript, str) or not transcript.strip() or len(transcript) > MAX_TRANSCRIPT:
                raise HTTPException(400, "Enter the words spoken in the reference recording.")
            encoded = payload.get("reference")
            if not isinstance(encoded, str):
                raise HTTPException(400, "Upload a WAV reference.")
            try:
                data = base64.b64decode(encoded, validate=True)
                if len(data) > MAX_REFERENCE_BYTES:
                    raise HTTPException(413, "The WAV must be 12 MiB or smaller.")
                with sf.SoundFile(BytesIO(data)) as wav:
                    if (wav.format not in {"WAV", "WAVEX"} or wav.channels not in (1, 2)
                            or not 8000 <= wav.samplerate <= 96000
                            or not 0 < wav.frames < 30 * wav.samplerate):
                        raise ValueError("Invalid WAV")
            except (ValueError, RuntimeError, binascii.Error):
                raise HTTPException(400, "Use a mono or stereo WAV shorter than 30 seconds.") from None
            reference.write_bytes(data)
        else:
            transcript = SAMPLE_TEXT
            try:
                subprocess.run(["espeak-ng", "-v", SAMPLE_VOICES[voice], "-w", str(reference), transcript],
                               check=True, timeout=10, capture_output=True)
            except (OSError, subprocess.SubprocessError):
                raise HTTPException(503, "The sample voice is temporarily unavailable.") from None
        try:
            return renderer(str(reference), transcript.strip(), text.strip())
        except Exception:
            # Backend errors can contain input data or internal paths.
            raise HTTPException(503, "The preview could not finish. Try a shorter passage or try again later.") from None


def create_app(renderer_factory=load_renderer):
    @asynccontextmanager
    async def lifespan(app):
        app.state.renderer = await run_in_threadpool(renderer_factory)
        yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    gpu = asyncio.Lock()
    visitors = 0

    @app.get("/")
    async def home():
        return Response(PAGE.read_text(encoding="utf-8"), media_type="text/html",
                        headers={"Referrer-Policy": "no-referrer", "X-Content-Type-Options": "nosniff"})

    @app.post("/preview")
    async def preview(request: Request):
        nonlocal visitors
        if visitors >= MAX_VISITORS:
            raise HTTPException(429, "The preview queue is full. Try again shortly.", headers={"Retry-After": "15"})
        visitors += 1
        try:
            payload = await read_payload(request)
            async with gpu:
                audio = await run_in_threadpool(render_request, app.state.renderer, payload)
            return Response(audio, media_type="audio/wav", headers={
                "Cache-Control": "no-store", "Content-Disposition": 'inline; filename="narraneer-preview.wav"',
                "X-Content-Type-Options": "nosniff",
            })
        finally:
            visitors -= 1

    return app


app = create_app()
