"""Kokoro inference on the signed-in user's private Gradio dedicated GPU Space."""
import tempfile
import threading
import time
from pathlib import Path

import soundfile as sf

from kokoro_hf.engine.runner import EngineRunner, ModelBase
from kokoro_hf.engines import hf_credentials, hf_setup
from kokoro_hf.engines.base import (
    BackendHooksMixin, ConfigField, ConfigFieldType, EngineCapabilities, Synthesis, VoiceInfo, common_fields,
)
from kokoro_hf.engines.kokoro_voices import LANGUAGES, VOICE_DB
from kokoro_hf.network import prefer_ipv4
from kokoro_hf.engines.registry import register_engine


class RemoteModel(ModelBase):
    engine_id = "kokoro_hf"
    display_name = "Kokoro (Hugging Face Space)"
    concurrency = "shared"

    def __init__(self):
        self.client = None
        self.downloads = None
        self.connection = None

    def _connect(self, token, repo):
        from gradio_client import Client
        prefer_ipv4()
        if not token:
            raise RuntimeError("Open Options > Hugging Face Space to connect your account.")
        import httpx
        from kokoro_hf.engines.audio8_hf import RETRY_DELAYS, _temporary_connection_error, checked_space

        def retry(action):
            for attempt in range(len(RETRY_DELAYS) + 1):
                try:
                    return action()
                except Exception as error:
                    if not _temporary_connection_error(error) or attempt == len(RETRY_DELAYS):
                        raise
                    # Keep this legacy remote backend as resilient as the
                    # Audio8 backend when a Space is waking or a route resets.
                    time.sleep(RETRY_DELAYS[attempt])

        def get(url):
            def request():
                response = httpx.get(url, headers={"Authorization": f"Bearer {token}"}, timeout=12,
                                     follow_redirects=True)
                response.raise_for_status()
                return response.json()

            return retry(request)

        _, url = checked_space(get, repo)
        if self.client is not None:
            self.client.close()
            self.downloads.cleanup()
            self.client = None
        self.downloads = tempfile.TemporaryDirectory(prefix="kokorohf-hf-")
        self.client = retry(lambda: Client(url, hf_token=token,
                                           download_files=self.downloads.name, verbose=False,
                                           analytics_enabled=False))
        self.connection = (token, repo)

    def synthesize(self, text, voice, speed, lang_code, params):
        connection = (hf_credentials.get_token(), hf_setup.selected_repo())
        if self.client is None or self.connection != connection:
            self._connect(*connection)
        stop = params.get("cancel_event") or threading.Event()
        if stop.is_set():
            raise RuntimeError("Render cancelled.")
        job = self.client.submit(text, voice, speed, api_name="/render")
        while not job.done():
            if stop.wait(0.25):
                job.cancel()
                raise RuntimeError("Render cancelled.")
        path, words = job.result()
        try:
            audio, rate = sf.read(path, dtype="float32")
        finally:
            if Path(path).resolve().is_relative_to(Path(self.downloads.name).resolve()):
                Path(path).unlink(missing_ok=True)
        if rate != self.sample_rate or audio.ndim != 1 or not audio.size:
            raise ValueError("The Space returned invalid audio. Expected mono 24 kHz.")
        return Synthesis(audio, words)


class RemoteBackend(BackendHooksMixin):
    id = RemoteModel.engine_id
    display_name = RemoteModel.display_name
    capabilities = EngineCapabilities(is_local_model=False, supports_multi_speaker_script=True,
                                      supports_word_timing=True)

    def __init__(self, engine=None):
        self.engine = engine or EngineRunner(RemoteModel())
        self.engine.pipeline = True

    @classmethod
    def get_config_schema(cls):
        return [
            ConfigField("lang_code", "Language", ConfigFieldType.CHOICE, default="a",
                        choices=LANGUAGES[:2], group="Generation"),
            ConfigField("voice", "Voice", ConfigFieldType.CHOICE, default="af_heart", group="Generation"),
            *common_fields(),
        ]

    def builtin_voices(self, lang_code=None):
        return [VoiceInfo(id=name, display_name=name, lang_code=code, is_custom=False)
                for code in ("a", "b") if lang_code in (None, code) for name in VOICE_DB[code]]

    def cancel(self):
        self.engine.cancel()


register_engine(RemoteBackend.id, RemoteBackend, display_name=RemoteBackend.display_name)
