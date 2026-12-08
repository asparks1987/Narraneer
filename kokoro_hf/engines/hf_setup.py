"""Provision and update user-owned private Narraneer renderers."""
import json
import hashlib
import os
import re
import tempfile
import time
from pathlib import Path

import httpx
import requests
from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.errors import RepositoryNotFoundError
from kokoro_hf.network import prefer_ipv4


HUB = "https://huggingface.co"
TOKEN_SETTINGS = f"{HUB}/settings/tokens"
ZEROGPU_ELIGIBILITY = f"{HUB}/docs/hub/spaces-zerogpu#using-and-hosting-zerogpu-spaces"
BILLING_SETTINGS = f"{HUB}/settings/billing"
SPACE_NAME = "narraneer-render"
PREVIOUS_SPACE_NAME = "kokorohf-render"
LEGACY_SPACE_NAME = "kokorogui-render"
ZERO_GPU = "zero-a10g"
T4_SMALL = "t4-small"
WORKER_FILES = ("app.py", "audio8_worker.py", "README.md", "requirements.txt", "packages.txt")
DEPLOY_DIR = Path(__file__).resolve().parents[2] / "deploy"
WORKER_DIR = DEPLOY_DIR / "space"
STATE_PATH = Path("hf-renderer.json")


class SetupError(RuntimeError):
    def __init__(self, message, *, link=""):
        super().__init__(message)
        self.link = link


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


def _worker_fingerprint(worker_dir: Path) -> str:
    """Stable content ID for the worker files deployed to a Space."""
    digest = hashlib.sha256()
    for name in WORKER_FILES:
        digest.update(name.encode("utf-8"))
        digest.update((worker_dir / name).read_bytes())
    return digest.hexdigest()


def _validated_name(value):
    if not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9_-]{0,93}[A-Za-z0-9])?", value) or "--" in value:
        raise SetupError("Enter a Space name using letters, numbers, underscores, or hyphens.")
    return value


def _http_status(error):
    return getattr(getattr(error, "response", None), "status_code", None)


def create_renderer_space(api, repo, token, new_hardware):
    """Create a private Space with the selected starting hardware."""
    options = {"space_hardware": new_hardware} if new_hardware is not None else {}
    try:
        api.create_repo(repo, repo_type="space", private=True, space_sdk="gradio",
                        token=token, exist_ok=False, **options)
    except Exception as error:
        code = _http_status(error)
        # Use Hub wording to classify denials without showing response bodies or tokens.
        reason = (getattr(error, "server_message", None) or "").replace(token, "").lower()
        if code == 401 or (code == 403 and re.search(r"\b(token|write access|scope)\b", reason)):
            message = "Hugging Face denied access. Use a token with permission to create and write Spaces in your account."
            link = TOKEN_SETTINGS
        elif code == 402 or (code in (400, 403, 422) and any(term in reason for term in (
            "plan", "billing", "subscription", "zerogpu", "zero gpu", "eligible", "quota", "upgrade", "pro account",
        ))):
            if new_hardware == ZERO_GPU:
                message = "Hugging Face denied ZeroGPU creation. Check your account eligibility and available Space slots."
                link = ZEROGPU_ELIGIBILITY
            else:
                message = "Hugging Face denied creation for this plan. Check billing or choose ZeroGPU."
                link = BILLING_SETTINGS
        elif code == 409:
            message = "This Space name is already in use. Check that your token can access it or choose another name."
            link = TOKEN_SETTINGS
        elif code == 403:
            message = "Hugging Face denied Space creation (HTTP 403). Check Space creation permissions and your account eligibility."
            link = ZEROGPU_ELIGIBILITY if new_hardware == ZERO_GPU else BILLING_SETTINGS
        elif code in (400, 422):
            message = f"Hugging Face rejected the Space creation request (HTTP {code}). Check the Space name and hardware eligibility."
            link = ZEROGPU_ELIGIBILITY if new_hardware == ZERO_GPU else BILLING_SETTINGS
        elif code == 429:
            message, link = "Hugging Face is rate-limiting Space creation. Wait a moment and retry.", ""
        else:
            message, link = "Space creation could not be confirmed. Check your Hugging Face account and retry.", ""
        raise SetupError(message, link=link) from None


def _request(call, cancel):
    # Space creation and first boot can briefly reset HTTPS connections while
    # the runtime is being assigned. Retry through that window before asking
    # the user to start setup again.
    delays = (1, 2, 4, 8, 15, 30)
    for attempt in range(len(delays) + 1):
        if cancel.is_set():
            raise SetupError("Hugging Face setup paused. Open setup to continue.")
        try:
            return call()
        except RepositoryNotFoundError:
            # This is a normal branch for first-time Space provisioning, not
            # a transport failure.  RepositoryNotFoundError derives from
            # requests.HTTPError -> OSError, so it must be excluded before
            # the broad network retry tuple below.
            raise
        except (requests.ConnectionError, requests.Timeout, httpx.TransportError, OSError):
            if attempt == len(delays):
                raise SetupError("Could not reach Hugging Face. Check the network and retry.") from None
            cancel.wait(delays[attempt])


def check_connection(token, name, cancel, status):
    """Check Hub access and Space metadata without mutating either resource.

    This deliberately does not call the renderer health endpoint: the action
    is a network diagnostic, not a synthesis request.  It distinguishes a
    reachable Hub, an inaccessible/missing Space, and a Space that is still
    starting while using the same IPv4/HTTPS policy and retry behavior as
    provisioning.
    """
    prefer_ipv4()
    name = _validated_name(name)
    api = HfApi(endpoint=HUB, token=token)
    status("Testing Hugging Face over IPv4/HTTPS…")
    identity = _request(lambda: api.whoami(token=token), cancel)
    owner = identity["name"]
    repo = f"{owner}/{name}"
    try:
        info = _request(lambda: api.space_info(repo, token=token, timeout=12), cancel)
    except RepositoryNotFoundError:
        return owner, repo, "NOT_FOUND", None
    if info.private is not True:
        return owner, repo, "NOT_PRIVATE", None
    if info.sdk != "gradio":
        return owner, repo, "NOT_GRADIO", None
    runtime = info.runtime or _request(lambda: api.get_space_runtime(repo, token=token), cancel)
    hardware = runtime.requested_hardware or runtime.hardware
    return owner, repo, runtime.stage or "UNKNOWN", hardware


def _probe(repo, token, cancel):
    from kokoro_hf.engines.audio8_hf import Audio8SpaceRun

    with Audio8SpaceRun(cancel, token=token, repo=repo) as run:
        run._connect()


def provision(token, name, cancel, status, *, new_hardware=T4_SMALL, api=None, probe=_probe, timeout=1800):
    """Create or resume only the Space this app created, or reuse a healthy one."""
    prefer_ipv4()
    name = _validated_name(name)
    api = api or HfApi(endpoint=HUB, token=token)
    status("Checking your Hugging Face account over IPv4/HTTPS…")
    try:
        identity = _request(lambda: api.whoami(token=token), cancel)
        owner = identity["name"]
    except SetupError:
        raise
    except Exception:
        raise SetupError("Hugging Face rejected the token. Check it and try again.", link=TOKEN_SETTINGS) from None
    repo = f"{owner}/{name}"
    saved_state = load_state()
    pending = saved_state.get("pending") == repo
    managed = saved_state.get("repo") == repo
    try:
        info = _request(lambda: api.space_info(repo, token=token, timeout=12), cancel)
    except RepositoryNotFoundError:
        access_token = (identity.get("auth") or {}).get("accessToken") or {}
        if access_token.get("role") == "read":
            raise SetupError("This token is read-only. Creating a Space requires a token with write access.",
                             link=TOKEN_SETTINGS) from None
        status("Creating your private ZeroGPU Space…" if new_hardware == ZERO_GPU else "Creating your private Gradio Space…")
        if cancel.is_set():
            raise SetupError("Hugging Face setup paused. Open setup to continue.")
        create_renderer_space(api, repo, token, new_hardware)
        save_state(pending=repo)
        pending = True
        info = _request(lambda: api.space_info(repo, token=token, timeout=12), cancel)
    except SetupError:
        raise
    except Exception:
        raise SetupError("Could not inspect the Space. Check your token permissions and retry.") from None

    runtime = info.runtime or _request(lambda: api.get_space_runtime(repo, token=token), cancel)
    if info.private is not True or info.sdk != "gradio":
        raise SetupError("That name is already used by a different Space. Choose another name.")

    hardware = runtime.requested_hardware or runtime.hardware
    if not hardware or (pending and new_hardware is None and hardware.startswith("cpu-")):
        raise SetupError(f"Select Nvidia T4 or another GPU tier in the hardware settings for {repo}, then retry setup.",
                         link=f"{HUB}/spaces/{repo}/settings")
    worker_dir = DEPLOY_DIR / "zerogpu" if hardware == ZERO_GPU else WORKER_DIR
    worker_fingerprint = _worker_fingerprint(worker_dir)
    if pending or managed:
        names = {item.rfilename for item in info.siblings or []}
        if names - {*WORKER_FILES, ".gitattributes"}:
            raise SetupError("This Space contains other files. Choose a different Space name.")
        has_worker = set(WORKER_FILES).issubset(names)
        needs_upload = pending and names <= {"README.md", ".gitattributes"}
        needs_upload = needs_upload or (managed and saved_state.get("worker_fingerprint") != worker_fingerprint)
        if needs_upload:
            status("Updating the Narraneer render worker…" if has_worker else "Uploading the Narraneer render worker…")
            if cancel.is_set():
                raise SetupError("Hugging Face setup paused. Open setup to continue.")
            try:
                api.create_commit(repo_id=repo, repo_type="space", token=token, parent_commit=info.sha,
                                  operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=worker_dir / name)
                                              for name in WORKER_FILES],
                                  commit_message="Update Narraneer Audio8 render worker")
            except Exception:
                raise SetupError("Could not upload the renderer. Check token write permissions and retry.") from None
            save_state(pending=repo, worker_fingerprint=worker_fingerprint)
            pending = True
        elif not has_worker:
            raise SetupError("This Space contains other files. Choose a different Space name.")

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and not cancel.is_set():
        runtime = _request(lambda: api.get_space_runtime(repo, token=token), cancel)
        if runtime.stage in ("BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR", "PAUSED"):
            raise SetupError(f"The Space could not start. See the build logs at {HUB}/spaces/{repo}.")
        if runtime.stage == "RUNNING" and runtime.hardware and runtime.hardware == hardware:
            status("Checking the Audio8 renderer…")
            try:
                probe(repo, token, cancel)
            except SetupError:
                raise
            except Exception:
                if not pending:
                    raise SetupError(
                        "This Space did not pass the Audio8 health check. Check its status or choose another name."
                    ) from None
            else:
                save_state(repo=repo, pending=None, worker_fingerprint=worker_fingerprint)
                return owner, repo
        else:
            status("Waiting for Hugging Face to build the renderer…")
        cancel.wait(8)
    if cancel.is_set():
        raise SetupError("Hugging Face setup paused. Open setup to continue.")
    raise SetupError(f"The Space is still starting. Retry setup or check {HUB}/spaces/{repo}.")
