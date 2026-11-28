import threading
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from huggingface_hub.errors import RepositoryNotFoundError

from kokoro_hf.engines import hf_credentials, hf_setup
from kokoro_hf.engines.audio8_hf import Audio8SpaceError, checked_space


TOKEN = "hf_test_token_123"


def test_legacy_plugin_imports_use_the_same_module():
    assert import_module("kokoro_gui.engines.registry") is import_module("kokoro_hf.engines.registry")


@pytest.mark.parametrize("existing", [False, True])
def test_installed_profile_preserves_existing_paths(tmp_path, monkeypatch, existing):
    from kokoro_hf.installer_support import prepare_installed_profile

    profile = tmp_path / ("KokoroGUI" if existing else "KokoroHF")
    if existing:
        profile.mkdir()
        (profile / "hf-renderer.json").write_text("{}", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("HF_HOME", str(profile / "huggingface"))
    monkeypatch.setenv("KOKOROHF_INSTALLED", "0")

    prepare_installed_profile()

    assert Path.cwd() == profile
    assert (profile / "presets" / "Default.json").is_file()
    assert (profile / "hf-renderer.json").is_file() is existing


def test_reads_existing_windows_credential(monkeypatch):
    monkeypatch.setattr(hf_credentials, "sys", SimpleNamespace(platform="win32"))
    monkeypatch.setattr(hf_credentials, "_api", lambda: None)
    monkeypatch.setattr(hf_credentials, "_read_token",
                        lambda _api, target: TOKEN if target == hf_credentials.LEGACY_TARGET else None)
    assert hf_credentials.saved_token() == TOKEN


def test_default_renderer_falls_back_to_existing_space():
    def get(url):
        if url.endswith("/whoami-v2"):
            return {"name": "owner"}
        if url.endswith("/" + hf_setup.SPACE_NAME):
            request = httpx.Request("GET", url)
            raise httpx.HTTPStatusError("missing", request=request, response=httpx.Response(404, request=request))
        assert url.endswith("/" + hf_setup.LEGACY_SPACE_NAME)
        return {"private": True, "sdk": "gradio", "subdomain": "owner-old-render",
                "runtime": {"hardware": {"current": "zero-a10g"}}}

    assert checked_space(get) == (
        f"owner/{hf_setup.LEGACY_SPACE_NAME}", "https://owner-old-render.hf.space"
    )


class Hub:
    def __init__(self, *, exists=False, private=True):
        self.exists = exists
        self.private = private
        self.created = []
        self.uploads = []
        self.runtime = SimpleNamespace(requested_hardware="zero-a10g", hardware="zero-a10g", stage="RUNNING")

    def whoami(self, *, token):
        assert token == TOKEN
        return {"name": "owner"}

    def space_info(self, repo, **kwargs):
        if not self.exists:
            raise RepositoryNotFoundError("missing")
        return SimpleNamespace(
            private=self.private, sdk="gradio", runtime=self.runtime, sha="base",
            siblings=[SimpleNamespace(rfilename="README.md")],
        )

    def create_repo(self, repo, **kwargs):
        self.created.append((repo, kwargs))
        self.exists = True

    def create_commit(self, **kwargs):
        self.uploads.append(kwargs)

    def get_space_runtime(self, repo, **kwargs):
        return self.runtime


@pytest.fixture
def state(tmp_path, monkeypatch):
    path = tmp_path / "hf-renderer.json"
    monkeypatch.setattr(hf_setup, "STATE_PATH", path)
    return path


def test_new_space_uploads_only_worker_files(state):
    api = Hub()
    checks = []
    assert hf_setup.provision(TOKEN, "my-renderer", threading.Event(), lambda _: None,
                              api=api, probe=lambda repo, *_: checks.append(repo)) == ("owner", "owner/my-renderer")
    repo, kwargs = api.created[0]
    assert repo == "owner/my-renderer"
    assert kwargs["private"] is True and kwargs["space_sdk"] == "gradio"
    assert kwargs["space_hardware"] == "zero-a10g" and kwargs["exist_ok"] is False
    assert {op.path_in_repo for op in api.uploads[0]["operations"]} == set(hf_setup.WORKER_FILES)
    assert api.uploads[0]["parent_commit"] == "base"
    assert checks == [repo]
    assert TOKEN not in state.read_text()


def test_reuse_preserves_existing_space(state):
    api = Hub(exists=True)
    _, repo = hf_setup.provision(TOKEN, "kokorohf-render", threading.Event(), lambda _: None,
                                 api=api, probe=lambda *_: None)
    assert repo == "owner/kokorohf-render" and not api.created and not api.uploads


def test_public_name_collision_is_never_modified(state):
    api = Hub(exists=True, private=False)
    with pytest.raises(hf_setup.SetupError, match="Choose another name"):
        hf_setup.provision(TOKEN, "kokorohf-render", threading.Event(), lambda _: None, api=api)
    assert not api.created and not api.uploads and not state.exists()


def test_invalid_token_is_redacted(state):
    api = Hub()
    api.whoami = lambda **_: (_ for _ in ()).throw(RuntimeError(TOKEN))
    with pytest.raises(hf_setup.SetupError, match="rejected the token") as error:
        hf_setup.provision(TOKEN, "my-renderer", threading.Event(), lambda _: None, api=api)
    assert TOKEN not in str(error.value) and not api.created


def test_cancelled_build_keeps_nonsensitive_retry_state(state):
    api = Hub()
    cancel = threading.Event()

    def cancel_when_upload_starts(message):
        if "Uploading" in message:
            cancel.set()

    with pytest.raises(hf_setup.SetupError, match="paused"):
        hf_setup.provision(TOKEN, "my-renderer", cancel, cancel_when_upload_starts, api=api)
    assert hf_setup.load_state() == {"pending": "owner/my-renderer"}
    assert not api.uploads


def test_selected_renderer_is_restricted_to_the_signed_in_owner():
    with pytest.raises(Audio8SpaceError, match="signed-in"):
        checked_space(lambda _: {"name": "owner"}, "someone-else/renderer")
