"""Authenticated, per-render Audio8 sessions on the Narraneer dedicated GPU Space."""
from __future__ import annotations

import json
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import ZipFile

import httpx
import numpy as np
import soundfile as sf

from kokoro_hf.engine.caching import voice_fingerprint
from kokoro_hf.engines import hf_credentials, hf_setup
from kokoro_hf.network import https_url, prefer_ipv4


MODEL_REVISION = "20e519d6e2c485ea1544f95f1fcaa6de6712bfc2"
SAMPLE_RATE = 44100
MAX_REFERENCE_SECONDS = 30
PROTOCOL = 3
MAX_SPACE_BATCH = 512
DEFAULT_SPACE_BATCH = 16
# A waking dedicated Space can take 20–40 seconds to accept its first request.
# Keep the retries bounded, but allow a complete slow-start window before the
# desktop reports a connectivity failure.
RETRY_DELAYS = (1, 2, 4, 8, 15, 30)
TRANSIENT_HTTP_STATUS = (408, 425, 429, 500, 502, 503, 504)


class Audio8SpaceError(RuntimeError):
    """A cloud render error suitable for the desktop status panel."""


class _ReferenceExpired(Audio8SpaceError):
    pass


class _WorkerBatchFailed(Audio8SpaceError):
    """Gradio reported a render exception without its underlying details."""


def _hidden_worker_error(exc):
    return (type(exc).__name__ == "AppError"
            and "has not enabled verbose error reporting" in str(exc).casefold())


@dataclass
class _Request:
    text: str
    voice: str
    transcript: str
    options: dict
    group: tuple
    result: Future


def checked_space(get, repo=None):
    """Resolve the signed-in user's renderer and require private dedicated GPU."""
    hub = "https://huggingface.co/api"
    owner = get(f"{hub}/whoami-v2")["name"]
    default_repo = repo is None
    repo = repo or f"{owner}/{hf_setup.SPACE_NAME}"
    prefix, _, name = repo.partition("/")
    if prefix.casefold() != owner.casefold() or "/" in name:
        raise Audio8SpaceError("Choose a renderer Space in the signed-in Hugging Face account.")
    hf_setup._validated_name(name)
    try:
        info = get(f"{hub}/spaces/{repo}")
    except httpx.HTTPStatusError as error:
        if not default_repo or error.response.status_code != 404:
            raise
        repo = f"{owner}/{hf_setup.PREVIOUS_SPACE_NAME}"
        try:
            info = get(f"{hub}/spaces/{repo}")
        except httpx.HTTPStatusError as legacy_error:
            if legacy_error.response.status_code != 404:
                raise
            repo = f"{owner}/{hf_setup.LEGACY_SPACE_NAME}"
            info = get(f"{hub}/spaces/{repo}")
    runtime = info.get("runtime") or get(f"{hub}/spaces/{repo}/runtime")
    hardware = runtime.get("hardware", {})
    if info.get("private") is not True or info.get("sdk") != "gradio" or not hardware.get("current"):
        raise Audio8SpaceError(f"Audio8 requires {repo} to be a private Gradio Space with active hardware.")
    if hardware.get("requested") not in (None, hardware.get("current")):
        raise Audio8SpaceError(f"Wait for the hardware change on {repo} to finish before rendering.")
    stage = runtime.get("stage")
    if stage in ("BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR", "PAUSED"):
        raise Audio8SpaceError(f"Audio8 Space is {stage}. Open {repo} to see its status.")
    subdomain = info.get("subdomain")
    url = info.get("host") or (f"https://{subdomain}.hf.space" if subdomain else None)
    try:
        url = https_url(url, host_suffix=".hf.space")
    except ValueError:
        raise Audio8SpaceError(f"Hugging Face returned an invalid app hostname for {repo}.")
    return repo, url


def _temporary_connection_error(exc):
    if _hidden_worker_error(exc):
        return False
    if (
        isinstance(exc, (httpx.TransportError, ConnectionError, TimeoutError, OSError))
        or (isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in TRANSIENT_HTTP_STATUS)
        or (isinstance(exc, ValueError) and str(exc) == "Server stopped.")
    ):
        return True
    # gradio-client can wrap a reset/timeout while fetching its config in a
    # plain ValueError or RuntimeError. Treat only clearly network-shaped
    # messages as transient; application errors must still surface immediately.
    message = str(exc).casefold()
    return any(token in message for token in (
        "connection reset", "connection aborted", "connection refused",
        "connection closed", "broken pipe", "timed out", "timeout",
        "network is unreachable", "could not fetch", "failed to fetch",
        "server stopped", "temporarily unavailable", "502 bad gateway",
        "503 service unavailable", "upstream", "not responding",
        "connection error", "network error",
    ))


def _job_error(exc):
    if isinstance(exc, Audio8SpaceError):
        return exc
    if isinstance(exc, hf_setup.SetupError):
        return Audio8SpaceError(str(exc))
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    message = str(exc).lower()
    if any(part in message for part in ("out of memory", "cuda out of memory", "batch too large", "too many items")):
        return Audio8SpaceError("The Audio8 Space ran out of GPU memory for this batch.")
    if "audio8_reference_expired" in message:
        return _ReferenceExpired("The Audio8 reference expired in the Space.")
    if "quota" in message or "gpu time remaining" in message:
        return Audio8SpaceError("ZeroGPU quota exhausted. Retry after it resets or connect a dedicated Space.")
    if status == 429:
        return Audio8SpaceError("Hugging Face rate limit reached. Retry later.")
    if status in (401, 403, 404) or "repositorynotfound" in type(exc).__name__.lower():
        return Audio8SpaceError("Cannot access your private Audio8 Space. Check hf auth login and the Space permissions.")
    if isinstance(exc, (ConnectionError, TimeoutError, OSError)) or any(
        part in type(exc).__name__.lower() for part in ("transport", "connect", "timeout", "network")
    ):
        return Audio8SpaceError("Could not reach the Audio8 Space. Check the network and retry.")
    if type(exc).__name__ == "AppError" and message.startswith(("audio8 ", "unsupported audio8")):
        return Audio8SpaceError(str(exc))
    return Audio8SpaceError("The Audio8 Space could not render. Check its status and build logs.")


class Audio8BatchRun:
    """Coalesce compatible clip requests and deliver results in caller order."""

    def __init__(self, cancel, batch_size, worker_name):
        self.cancel = cancel
        self.batch_size = batch_size
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=worker_name)
        self._condition = threading.Condition()
        self._pending = []
        self._scheduled = False
        self._failure = None

    def _validate_reference(self, voice, transcript):
        pass

    def _check_cancel(self):
        if self.cancel.is_set():
            raise RuntimeError("Render cancelled.")

    def _normalize_error(self, error):
        return error

    def render(self, texts, voice, transcript, options):
        """Yield a clip's results in its original order, even across batches."""
        self._check_cancel()
        self._validate_reference(voice, transcript)
        group = (voice_fingerprint(voice), transcript, tuple(sorted(options.items())))
        requests = [_Request(text, voice, transcript, dict(options), group, Future()) for text in texts]
        if not requests:
            return
        with self._condition:
            if self._failure is not None:
                raise self._failure
            self._pending.extend(requests)
            if not self._scheduled:
                self._scheduled = True
                self._executor.submit(self._drain)
            self._condition.notify()
        for request in requests:
            audio = request.result.result()
            self._check_cancel()
            yield audio

    def _take_batch(self):
        with self._condition:
            if not self._pending:
                self._scheduled = False
                return []
            group = self._pending[0].group
            self._condition.wait_for(
                lambda: sum(item.group == group for item in self._pending) >= self.batch_size,
                # Large chapter batches need time for the clip workers to
                # resolve their references and read the cache. Keep small
                # previews responsive while allowing large runs to fill.
                timeout=min(0.5, 0.04 + 0.004 * (self.batch_size - 1)),
            )
            batch = self._select_batch([item for item in self._pending if item.group == group])
            selected = {id(item) for item in batch}
            self._pending = [item for item in self._pending if id(item) not in selected]
            return batch

    def _select_batch(self, compatible):
        return compatible[:self.batch_size]

    def _drain(self):
        while batch := self._take_batch():
            try:
                self._check_cancel()
                results = self._render_batch(batch)
                if len(results) != len(batch):
                    raise RuntimeError("The Audio8 worker returned the wrong number of segments.")
            except Exception as exc:
                error = self._normalize_error(exc)
                with self._condition:
                    self._failure = error
                    batch.extend(self._pending)
                    self._pending.clear()
                    self._scheduled = False
                for item in batch:
                    item.result.set_exception(error)
                return
            for item, audio in zip(batch, results, strict=True):
                if isinstance(audio, Exception):
                    item.result.set_exception(audio)
                else:
                    item.result.set_result(audio)

class Audio8SpaceRun(Audio8BatchRun):
    """Batch compatible pending segments from clip workers into one GPU queue."""

    def __init__(self, cancel_event, batch_size=1, on_status=None, *, token=None, repo=None):
        super().__init__(cancel_event, max(1, min(int(batch_size), MAX_SPACE_BATCH)), "audio8-space")
        self.on_status = on_status
        self._downloads = TemporaryDirectory(prefix="kokorohf-audio8-", ignore_cleanup_errors=True)
        self._client = None
        self._token = token
        self._repo = repo
        self._references = {}
        self.gpu_seconds = 0.0
        self.render_seconds = 0.0
        self.render_requests = 0
        self.gpu_name = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._executor.shutdown(wait=True)
        try:
            close = getattr(self._client, "close", None)
            if close is not None:
                close()
        finally:
            self._downloads.cleanup()

    def _check_cancel(self):
        if self.cancel.is_set():
            raise Audio8SpaceError("Audio8 Space render cancelled.")

    def _retry_connection(self, action):
        for attempt in range(len(RETRY_DELAYS) + 1):
            self._check_cancel()
            try:
                result = action()
            except Exception as exc:
                self._check_cancel()
                if not _temporary_connection_error(exc):
                    raise
                if attempt == len(RETRY_DELAYS):
                    raise Audio8SpaceError(
                        "Could not reach the Audio8 Space after several attempts. Check the connection and try again."
                    ) from exc
                if self.on_status:
                    self.on_status(
                        f"Reconnecting to Hugging Face (retry {attempt + 1} of {len(RETRY_DELAYS)})…", False,
                    )
                self.cancel.wait(RETRY_DELAYS[attempt])
            else:
                if attempt and self.on_status:
                    self.on_status("Connected to Hugging Face. Continuing Audio8 render…", False)
                return result

    _normalize_error = staticmethod(_job_error)

    def _validate_reference(self, voice, transcript):
        if not voice or not Path(voice).is_file() or not transcript.strip():
            raise Audio8SpaceError("Audio8 needs a saved reference WAV and its transcript.")
        try:
            reference = sf.info(voice)
        except (OSError, RuntimeError, ValueError):
            raise Audio8SpaceError("Audio8 could not read the saved voice reference WAV.") from None
        if reference.frames > reference.samplerate * MAX_REFERENCE_SECONDS:
            raise Audio8SpaceError(
                f"The Audio8 voice reference is {reference.duration:.1f} seconds. "
                f"Use a recording of {MAX_REFERENCE_SECONDS} seconds or less with a matching transcript."
            )

    def _connect(self):
        import httpx
        from gradio_client import Client
        prefer_ipv4()
        if self.on_status:
            self.on_status("Connecting to Hugging Face over IPv4/HTTPS…", False)
        token = self._token or hf_credentials.get_token()
        if not token:
            raise Audio8SpaceError("Open Options > Hugging Face Space to connect your account.")
        headers = {"Authorization": f"Bearer {token}"}

        def get(address):
            def request():
                response = httpx.get(address, headers=headers, timeout=httpx.Timeout(12, connect=20),
                                     follow_redirects=True)
                response.raise_for_status()
                return response.json()

            return self._retry_connection(request)

        repo, url = checked_space(get, self._repo or hf_setup.selected_repo())

        def check_health():
            response = httpx.post(f"{url.rstrip('/')}/gradio_api/run/audio8_status",
                                  headers=headers, json={"data": []},
                                  timeout=httpx.Timeout(20, connect=30), follow_redirects=True)
            if response.status_code in TRANSIENT_HTTP_STATUS:
                response.raise_for_status()
            return response

        health = self._retry_connection(check_health)
        if health.status_code == 404:
            raise Audio8SpaceError(f"{repo} is starting or does not expose the Audio8 API. Check the Space and retry.")
        health.raise_for_status()
        try:
            status = json.loads(health.json()["data"][0])
        except (ValueError, TypeError, KeyError, IndexError):
            status = None
        if (not isinstance(status, dict) or status.get("protocol") != PROTOCOL
                or status.get("model_revision") != MODEL_REVISION or status.get("sample_rate") != SAMPLE_RATE
                or type(status.get("max_batch")) is not int or status["max_batch"] < 1):
            raise Audio8SpaceError(f"The worker on {repo} is incompatible. Deploy a compatible Space worker and retry.")

        self._client = self._retry_connection(lambda: Client(
            url, hf_token=token, download_files=self._downloads.name, verbose=False,
            analytics_enabled=False, max_workers=3, httpx_kwargs={"timeout": httpx.Timeout(75, read=None)},
        ))
        requested = self.batch_size
        self.batch_size = min(requested, status["max_batch"])
        if self.on_status:
            message = f"Rendering Audio8 on Hugging Face ({repo})."
            if self.batch_size < requested:
                message += f" This Space limits batches to {self.batch_size} (requested {requested})."
            self.on_status(message, False)

    def _call(self, endpoint, *args):
        return self._retry_connection(lambda: self._submit_job(endpoint, *args))

    def _submit_job(self, endpoint, *args):
        self._check_cancel()
        job = self._client.submit(*args, api_name=endpoint)
        while not job.done():
            if self.cancel.wait(0.2):
                job.cancel()
                self._check_cancel()
        self._check_cancel()
        return job.result()

    def _prepare(self, item):
        from gradio_client import handle_file

        ref = item.group[:2]
        if ref not in self._references:
            result = self._call("/audio8_reference", handle_file(item.voice), item.transcript)
            if result.get("protocol") != PROTOCOL or not result.get("reference_id"):
                raise Audio8SpaceError("The Audio8 Space returned incompatible reference data.")
            self.gpu_seconds += float(result["gpu_seconds"])
            self._references[ref] = result["reference_id"]
        return self._references[ref]

    def _render_batch(self, batch):
        if self._client is None:
            self._connect()
        # The first batch may have been queued before the Space advertised its limit.
        rendered = []
        start = 0
        while start < len(batch):
            end = start + self.batch_size
            rendered.extend(self._render_request_with_capacity_retry(batch[start:end]))
            start = end
        return rendered

    def _render_request_with_capacity_retry(self, batch):
        """Retry smaller batches when the worker cannot complete a large one."""
        try:
            return self._render_request(batch)
        except Audio8SpaceError as error:
            message = str(error).casefold()
            hidden_failure = isinstance(error, _WorkerBatchFailed)
            capacity = any(part in message for part in ("out of gpu memory", "batch too large", "too many items"))
            capacity = capacity or (hidden_failure and len(batch) > 16)
            if not capacity or len(batch) <= 1:
                raise
            midpoint = max(1, len(batch) // 2)
            if self.on_status:
                reason = "Space batch failed" if hidden_failure else "GPU batch was too large"
                self.on_status(f"{reason}; retrying as {midpoint}+{len(batch) - midpoint}…", False)
            self.batch_size = min(self.batch_size, len(batch) - midpoint)
            self.cancel.wait(0)
            return (self._render_request_with_capacity_retry(batch[:midpoint])
                    + self._render_request_with_capacity_retry(batch[midpoint:]))

    def _render_request(self, batch):
        ref_id = self._prepare(batch[0])
        texts = [item.text for item in batch]
        start = monotonic()
        try:
            path, info = self._call("/audio8_render", texts, batch[0].options, ref_id)
        except Exception as exc:
            if _hidden_worker_error(exc):
                raise _WorkerBatchFailed(
                    f"The Space worker failed while rendering {len(texts)} segments. "
                    "Check the Space runtime logs for the underlying error."
                ) from exc
            error = _job_error(exc)
            if isinstance(error, _ReferenceExpired):
                self._references.pop(batch[0].group[:2], None)
                ref_id = self._prepare(batch[0])
                path, info = self._call("/audio8_render", texts, batch[0].options, ref_id)
            else:
                if error is exc:
                    raise
                raise error from exc
        self.render_seconds += monotonic() - start
        self.render_requests += 1
        if (info.get("protocol") != PROTOCOL or info.get("model_revision") != MODEL_REVISION
                or len(info.get("items", [])) != len(texts) or not info.get("gpu")):
            raise Audio8SpaceError("The Audio8 Space returned an incomplete or incompatible response.")
        self.gpu_seconds += float(info["gpu_seconds"])
        self.gpu_name = info["gpu"]
        if self.on_status:
            message = f"Hugging Face: {len(texts)}/{self.batch_size} segments sent"
            groups = info.get("gpu_batch_sizes")
            if isinstance(groups, list) and groups and all(type(size) is int and size > 0 for size in groups):
                message += f" · GPU batches: {', '.join(map(str, groups))}"
            self.on_status(message, False)
        root = Path(self._downloads.name).resolve()
        downloaded = Path(path).resolve() if path else None
        if downloaded is not None and not downloaded.is_relative_to(root):
            raise Audio8SpaceError("The Audio8 Space returned an invalid audio path.")
        try:
            with (ZipFile(downloaded) if downloaded else nullcontext()) as bundle:
                return [self._read_piece(bundle, item, len(texts)) for item in info["items"]]
        finally:
            if downloaded is not None:
                downloaded.unlink(missing_ok=True)

    @staticmethod
    def _read_piece(bundle, item, count):
        if item.get("error") == "audio_artifact":
            return Audio8SpaceError(
                "Audio8 detected a noise burst even after retrying this segment. "
                "Try regenerating the clip or use Local rendering."
            )
        if item.get("error") == "token_limit":
            return Audio8SpaceError(
                "Audio8 reached its token limit before finishing a segment. Increase Max New Tokens or use shorter segments."
            )
        if item.get("error") == "empty_audio":
            return Audio8SpaceError("Audio8 produced no speech for a segment.")
        index, samples = item.get("wav_index"), item.get("samples")
        if (bundle is None or type(index) is not int or not 0 <= index < count
                or type(samples) is not int or not 0 < samples <= 2048 * 2048):
            raise Audio8SpaceError("The Audio8 Space returned an invalid batch index or size.")
        wav = bundle.getinfo(f"{index}.wav")
        if wav.file_size > samples * 4 + 4096:
            raise Audio8SpaceError("The Audio8 Space returned an invalid WAV size.")
        audio, rate = sf.read(BytesIO(bundle.read(wav)), dtype="float32")
        if rate != SAMPLE_RATE or audio.ndim != 1 or len(audio) != samples or not np.isfinite(audio).all():
            raise Audio8SpaceError("The Audio8 Space returned invalid audio. Expected mono 44.1 kHz speech.")
        return audio
