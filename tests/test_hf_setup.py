import threading
from types import SimpleNamespace

import pytest
from huggingface_hub.errors import RepositoryNotFoundError

from kokoro_gui.engines import hf_setup
from kokoro_gui.engines.audio8_hf import Audio8SpaceError, checked_space


TOKEN = "hf_test_token_123"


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
    _, repo = hf_setup.provision(TOKEN, "kokorogui-render", threading.Event(), lambda _: None,
                                 api=api, probe=lambda *_: None)
    assert repo == "owner/kokorogui-render" and not api.created and not api.uploads


def test_public_name_collision_is_never_modified(state):
    api = Hub(exists=True, private=False)
    with pytest.raises(hf_setup.SetupError, match="Choose another name"):
        hf_setup.provision(TOKEN, "kokorogui-render", threading.Event(), lambda _: None, api=api)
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
