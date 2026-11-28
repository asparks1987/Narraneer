"""Provision a user-owned private renderer without changing existing Spaces."""
import json
import os
import re
import tempfile
import time
from pathlib import Path

import httpx
import requests
from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.errors import RepositoryNotFoundError


HUB = "https://huggingface.co"
SPACE_NAME = "kokorohf-render"
LEGACY_SPACE_NAME = "kokorogui-render"
SPACE_HARDWARE = "zero-a10g"
WORKER_FILES = ("app.py", "audio8_worker.py", "README.md", "requirements.txt", "packages.txt")
WORKER_DIR = Path(__file__).resolve().parents[2] / "deploy" / "zerogpu"
STATE_PATH = Path("hf-renderer.json")


class SetupError(RuntimeError):
    pass


def load_state():
    try:
        state = json.loads(STATE_PATH.read_text(encoding="utf-8"))
        if isinstance(state, dict):
            return state
    except (ValueError, OSError):
        pass
    return {}


def save_state(**changes):
    state = {**load_state(), **changes}
    descriptor, path = tempfile.mkstemp(prefix="hf-renderer-", suffix=".json", dir=STATE_PATH.absolute().parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as file:
            json.dump(state, file)
        os.replace(path, STATE_PATH)
    finally:
        if os.path.exists(path):
            os.unlink(path)


def selected_repo():
    return load_state().get("repo") or None


def _validated_name(value):
    if not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9_-]{0,93}[A-Za-z0-9])?", value) or "--" in value:
        raise SetupError("Enter a Space name using letters, numbers, underscores, or hyphens.")
    return value


def _http_status(error):
    return getattr(getattr(error, "response", None), "status_code", None)


def _request(call, cancel):
    for attempt in range(5):
        if cancel.is_set():
            raise SetupError("Hugging Face setup paused. Open setup to continue.")
        try:
            return call()
        except (requests.ConnectionError, requests.Timeout, httpx.TransportError):
            if attempt == 4:
                raise SetupError("Could not reach Hugging Face. Check the network and retry.") from None
            cancel.wait(1)


def _probe(repo, token, cancel):
    from kokoro_hf.engines.audio8_hf import Audio8SpaceRun

    with Audio8SpaceRun(cancel, token=token, repo=repo) as run:
        run._connect()


def provision(token, name, cancel, status, *, api=None, probe=_probe, timeout=1800):
    """Create or resume only the Space this app created, or reuse a healthy one."""
    name = _validated_name(name)
    api = api or HfApi(endpoint=HUB, token=token)
    status("Checking your Hugging Face account…")
    try:
        owner = _request(lambda: api.whoami(token=token), cancel)["name"]
    except SetupError:
        raise
    except Exception:
        raise SetupError("Hugging Face rejected the token. Check it and try again.") from None
    repo = f"{owner}/{name}"
    pending = load_state().get("pending") == repo
    try:
        info = _request(lambda: api.space_info(repo, token=token, timeout=12), cancel)
    except RepositoryNotFoundError:
        status("Creating your private Gradio ZeroGPU Space…")
        if cancel.is_set():
            raise SetupError("Hugging Face setup paused. Open setup to continue.")
        try:
            api.create_repo(repo, repo_type="space", private=True, space_sdk="gradio",
                            space_hardware=SPACE_HARDWARE, token=token, exist_ok=False)
        except Exception as error:
            if _http_status(error) in (400, 401, 402, 403, 422):
                raise SetupError(
                    "Hugging Face could not create this ZeroGPU Space. Check token write permissions, "
                    "account eligibility, and the number of Spaces already in your account."
                ) from None
            if _http_status(error) == 409:
                raise SetupError("This Space name is already in use. Choose another name.") from None
            raise SetupError("Space creation could not be confirmed. Check your Hugging Face account and retry.") from None
        save_state(pending=repo)
        pending = True
        info = _request(lambda: api.space_info(repo, token=token, timeout=12), cancel)
    except SetupError:
        raise
    except Exception:
        raise SetupError("Could not inspect the Space. Check your token permissions and retry.") from None

    runtime = info.runtime or _request(lambda: api.get_space_runtime(repo, token=token), cancel)
    if (info.private is not True or info.sdk != "gradio"
            or (runtime.requested_hardware or runtime.hardware) != SPACE_HARDWARE):
        raise SetupError("That name is already used by a different Space. Choose another name.")

    if pending:
        names = {item.rfilename for item in info.siblings or []}
        if names <= {"README.md", ".gitattributes"}:
            status("Uploading the KokoroHF render worker…")
            if cancel.is_set():
                raise SetupError("Hugging Face setup paused. Open setup to continue.")
            try:
                api.create_commit(repo_id=repo, repo_type="space", token=token, parent_commit=info.sha,
                                  operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=WORKER_DIR / name)
                                              for name in WORKER_FILES],
                                  commit_message="Install KokoroHF ZeroGPU renderer")
            except Exception:
                raise SetupError("Could not upload the renderer. Check token write permissions and retry.") from None
        elif not set(WORKER_FILES).issubset(names) or names - {*WORKER_FILES, ".gitattributes"}:
            raise SetupError("This Space contains other files. Choose a different Space name.")

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and not cancel.is_set():
        runtime = _request(lambda: api.get_space_runtime(repo, token=token), cancel)
        if runtime.stage in ("BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR", "PAUSED"):
            raise SetupError(f"The Space could not start. See the build logs at {HUB}/spaces/{repo}.")
        if runtime.stage == "RUNNING" and runtime.hardware == SPACE_HARDWARE:
            status("Checking the Audio8 renderer…")
            try:
                probe(repo, token, cancel)
            except Exception:
                if not pending:
                    raise SetupError(
                        "This Space did not pass the Audio8 health check. Check its status or choose another name."
                    ) from None
            else:
                return owner, repo
        else:
            status("Waiting for Hugging Face to build the renderer…")
        cancel.wait(8)
    if cancel.is_set():
        raise SetupError("Hugging Face setup paused. Open setup to continue.")
    raise SetupError(f"The Space is still starting. Retry setup or check {HUB}/spaces/{repo}.")
