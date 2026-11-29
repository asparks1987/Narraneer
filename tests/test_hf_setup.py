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


def test_windows_profile_permissions_repair_only_denied_managed_folders(tmp_path, monkeypatch):
    from kokoro_hf import windows_profile_access as access

    profile = tmp_path / "KokoroHF"
    voices = profile / "custom_voices"
    cache = profile / "cache"
    linked = profile / "presets"
    existing = {profile, voices, cache, linked / "fx"}
    denied = {voices, cache}
    grants = []
    monkeypatch.setattr(access, "_real_directory", lambda path: path in existing)
    monkeypatch.setattr(access, "_can_use_directory", lambda path: path not in denied)
    monkeypatch.setattr(access, "_current_user_sid", lambda: "S-1-5-21-123")

    def grant(name, *args):
        grants.append((name, *args))
        if args[0] == str(voices):
            denied.remove(voices)
        else:
            raise PermissionError("Windows denied the ACL change")

    monkeypatch.setattr(access, "_run_windows_tool", grant)
    assert access.repair_profile_access(profile) == [cache]
    assert [command[1] for command in grants] == [str(cache), str(voices)]
    assert all(command[2:] == ("/grant", "*S-1-5-21-123:(M)", "/L", "/Q") for command in grants)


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
                "runtime": {"hardware": {"current": "t4-small"}}}

    assert checked_space(get) == (
        f"owner/{hf_setup.LEGACY_SPACE_NAME}", "https://owner-old-render.hf.space"
    )


class Hub:
    def __init__(self, *, exists=False, private=True):
        self.exists = exists
        self.private = private
        self.created = []
        self.uploads = []
        self.runtime = SimpleNamespace(requested_hardware="t4-small", hardware="t4-small", stage="RUNNING")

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


@pytest.mark.parametrize(("hardware", "folder"), [("t4-small", "space"), ("zero-a10g", "zerogpu")])
def test_new_space_uploads_only_worker_files(state, hardware, folder):
    api = Hub()
    api.runtime.hardware = api.runtime.requested_hardware = hardware
    checks = []
    assert hf_setup.provision(TOKEN, "my-renderer", threading.Event(), lambda _: None,
                              new_hardware=hf_setup.ZERO_GPU if hardware == hf_setup.ZERO_GPU else None,
                              api=api, probe=lambda repo, *_: checks.append(repo)) == ("owner", "owner/my-renderer")
    repo, kwargs = api.created[0]
    assert repo == "owner/my-renderer"
    assert kwargs["private"] is True and kwargs["space_sdk"] == "gradio"
    assert kwargs["exist_ok"] is False
    if hardware == hf_setup.ZERO_GPU:
        assert kwargs["space_hardware"] == hf_setup.ZERO_GPU
    else:
        assert "space_hardware" not in kwargs
    assert {op.path_in_repo for op in api.uploads[0]["operations"]} == set(hf_setup.WORKER_FILES)
    assert api.uploads[0]["parent_commit"] == "base"
    assert all(Path(op.path_or_fileobj).parent.name == folder for op in api.uploads[0]["operations"])
    assert checks == [repo]
    assert TOKEN not in state.read_text()


def test_reuse_preserves_existing_space(state):
    api = Hub(exists=True)
    _, repo = hf_setup.provision(TOKEN, "kokorohf-render", threading.Event(), lambda _: None,
                                 api=api, probe=lambda *_: None)
    assert repo == "owner/kokorohf-render" and not api.created and not api.uploads


@pytest.mark.parametrize("hardware,folder", [("l4x1", "space"), ("zero-a10g", "zerogpu")])
def test_sync_updates_only_changed_runtime_files(tmp_path, hardware, folder):
    api = Hub(exists=True)
    api.runtime.hardware = api.runtime.requested_hardware = hardware
    source = hf_setup.DEPLOY_DIR / folder
    for name in hf_setup.WORKER_FILES:
        (tmp_path / name).write_bytes((source / name).read_bytes())
    worker = tmp_path / "audio8_worker.py"
    current = worker.read_bytes()
    worker.write_bytes(current.replace(b"PROTOCOL = 3", b"PROTOCOL = 2"))
    info = api.space_info("owner/renderer")
    info.siblings = [
        SimpleNamespace(rfilename=file.name, blob_id=hf_setup._git_blob_id(file.read_bytes()))
        for file in tmp_path.iterdir()
    ]
    api.space_info = lambda *_, **__: info
    api.hf_hub_download = lambda repo, name, **_: tmp_path / name

    cancel = threading.Event()
    messages = []
    fingerprint = hf_setup.sync_renderer("owner/renderer", TOKEN, cancel, messages.append, api=api)
    assert messages and api.uploads[0]["parent_commit"] == "base"
    operation, = api.uploads[0]["operations"]
    assert operation.path_in_repo == "audio8_worker.py"
    assert operation.path_or_fileobj == current.replace(b"\r\n", b"\n")

    sibling = next(item for item in info.siblings if item.rfilename == worker.name)
    sibling.blob_id = hf_setup._git_blob_id(operation.path_or_fileobj)
    assert hf_setup.sync_renderer("owner/renderer", TOKEN, cancel, messages.append, api=api) == fingerprint
    assert len(api.uploads) == 1

    for path, original, replacement in [
        (worker, b"PROTOCOL = 3", b"PROTOCOL = 999"),
        (tmp_path / "README.md", b"KokoroHF Render", b"Other Space"),
    ]:
        worker.write_bytes(current)
        path.write_bytes(path.read_bytes().replace(original, replacement))
        sibling.blob_id = "outdated"
        assert hf_setup.sync_renderer("owner/renderer", TOKEN, cancel, messages.append, api=api) is None
        assert len(api.uploads) == 1


def test_default_requests_zerogpu_at_creation(state):
    api = Hub()
    api.runtime.hardware = api.runtime.requested_hardware = hf_setup.ZERO_GPU
    hf_setup.provision(TOKEN, "renderer", threading.Event(), lambda _: None, api=api, probe=lambda *_: None)
    assert api.created[0][1]["space_hardware"] == hf_setup.ZERO_GPU


def test_t4_setup_waits_for_manual_hardware_selection(state):
    api = Hub()
    api.runtime.hardware = api.runtime.requested_hardware = "cpu-basic"
    with pytest.raises(hf_setup.SetupError, match="Select Nvidia T4") as error:
        hf_setup.provision(TOKEN, "renderer", threading.Event(), lambda _: None, new_hardware=None, api=api)
    assert error.value.link == "https://huggingface.co/spaces/owner/renderer/settings"
    assert "space_hardware" not in api.created[0][1]
    assert hf_setup.load_state() == {"pending": "owner/renderer"}
    assert not api.uploads


@pytest.mark.parametrize(("code", "reason", "message", "link"), [
    (403, "Your token does not have write access", "permission to create", hf_setup.TOKEN_SETTINGS),
    (403, "A paid plan is required for this hardware", "ZeroGPU creation", hf_setup.ZEROGPU_ELIGIBILITY),
    (403, "Denied", "HTTP 403", hf_setup.ZEROGPU_ELIGIBILITY),
    (409, "Already exists", "already in use", hf_setup.TOKEN_SETTINGS),
])
def test_creation_denial_provides_actionable_feedback(state, code, reason, message, link):
    api = Hub()

    def deny(*args, **kwargs):
        error = RuntimeError(TOKEN)
        error.response = SimpleNamespace(status_code=code)
        error.server_message = reason + " " + TOKEN
        raise error

    api.create_repo = deny
    with pytest.raises(hf_setup.SetupError, match=message) as error:
        hf_setup.provision(TOKEN, "renderer", threading.Event(), lambda _: None, api=api)
    assert error.value.link == link
    assert TOKEN not in str(error.value)
    assert not state.exists() and not api.uploads


def test_read_token_can_reconnect_but_cannot_create(state):
    api = Hub()
    api.whoami = lambda **_: {"name": "owner", "auth": {"accessToken": {"role": "read"}}}
    with pytest.raises(hf_setup.SetupError, match="read-only"):
        hf_setup.provision(TOKEN, "renderer", threading.Event(), lambda _: None, api=api)
    assert not api.created
    api.exists = True
    assert hf_setup.provision(TOKEN, "renderer", threading.Event(), lambda _: None,
                              api=api, probe=lambda *_: None) == ("owner", "owner/renderer")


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
