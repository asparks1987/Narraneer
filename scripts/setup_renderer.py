"""Publish just the render worker to the user's private dedicated GPU Space."""
import argparse
from getpass import getpass
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# Apply the same IPv4/ordinary HTTPS policy used by the desktop before the
# Hugging Face clients are imported.  This script is also used standalone.
from kokoro_hf.network import configure_http_transport, prefer_ipv4

configure_http_transport()

import httpx
import requests
# This script is also launched as a standalone process by the desktop setup
# flow, so it cannot rely on kokoro_hf.__init__ having configured transport
# policy first.

from huggingface_hub import CommitOperationAdd, HfApi, get_token, login
from huggingface_hub.errors import RepositoryNotFoundError

from kokoro_hf.engines.hf_setup import (
    DEPLOY_DIR, LEGACY_SPACE_NAME, SPACE_NAME, T4_SMALL, ZERO_GPU,
    SetupError, _validated_name, create_renderer_space,
)

ROOT = Path(__file__).resolve().parents[1]
FILES = ["app.py", "audio8_worker.py", "README.md", "requirements.txt", "packages.txt"]


def retry_connection(action):
    # Allow a dedicated Space and its HTTPS endpoint to wake without making
    # the user restart setup manually.
    delays = (1, 2, 4, 8, 15, 30)
    for attempt in range(len(delays) + 1):
        try:
            return action()
        except (requests.ConnectionError, requests.Timeout, httpx.TransportError, OSError):
            if attempt == len(delays):
                raise
            print("Connection interrupted. Retrying...", flush=True)
            time.sleep(delays[attempt])


def smoke_test(repo=None, *, dedicated=False):
    import soundfile as sf
    from kokoro_hf.engines.audio8_hf import Audio8SpaceRun, DEFAULT_SPACE_BATCH

    reference_text = "The remote renderer is ready. This synthetic recording checks voice cloning and pacing."
    with Audio8SpaceRun(threading.Event(), batch_size=DEFAULT_SPACE_BATCH if dedicated else 2, repo=repo) as run:
        run._connect()
        if dedicated:
            print(f"Audio8 dedicated Space health check passed. Worker accepts "
                  f"{run.batch_size} segments per request.", flush=True)
            return
        wav, words = run._call("/render", reference_text, "af_heart", 1)
        sample = sf.info(wav)
        if sample.samplerate != 24000 or sample.frames <= 0 or not words:
            raise RuntimeError("The Kokoro test returned incomplete audio or timings.")
        print(f"Kokoro smoke test passed. Generated {sample.duration:.2f}s of speech.", flush=True)
        pieces = list(run.render(["The Audio8 Space is ready.", "This is a second test of the cloned voice."],
                                 wav, reference_text,
                                 dict(max_new_tokens=400, temperature=0.8, top_p=0.95, top_k=50)))
        audio_seconds = sum(len(piece) for piece in pieces) / 44100
        print(f"Audio8 GPU test passed on {run.gpu_name}. Generated {audio_seconds:.2f}s of speech "
              f"using {run.gpu_seconds:.2f}s of measured GPU work.", flush=True)


def main():
    prefer_ipv4()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the existing Space without uploading.")
    parser.add_argument("--existing", action="store_true", help="Update the existing Space only.")
    parser.add_argument("--smoke", action="store_true", help="Test the published worker without uploading.")
    parser.add_argument("--space", help="Space name within your Hugging Face account.")
    parser.add_argument("--hardware", choices=("t4", "zerogpu", "dedicated"), default="t4",
                        help="New Space hardware. T4 Small is the paid default. Use dedicated to select another tier in the browser.")
    args = parser.parse_args()
    api = HfApi()
    if not get_token():
        if args.existing or args.check or args.smoke:
            raise SystemExit("Sign in with hf auth login using a token with write access to your renderer.")
        token = getpass("Paste your Hugging Face write token here (hidden): ").strip()
        if not token:
            raise SystemExit("Setup stopped because the token was empty.")
        retry_connection(lambda: login(token=token, add_to_git_credential=False))
    def identity():
        response = httpx.get(f"{api.endpoint}/api/whoami-v2",
                             headers={"Authorization": f"Bearer {get_token()}"}, timeout=12)
        response.raise_for_status()
        return response.json()["name"]

    owner = retry_connection(identity)
    repo = f"{owner}/{_validated_name(args.space) if args.space else SPACE_NAME}"
    if args.smoke:
        smoke_test(repo)
        return
    try:
        info = retry_connection(lambda: api.space_info(repo, timeout=12))
    except RepositoryNotFoundError:
        info = None
        if not args.space:
            previous = f"{owner}/{LEGACY_SPACE_NAME}"
            try:
                info = retry_connection(lambda: api.space_info(previous, timeout=12))
            except RepositoryNotFoundError:
                pass
            else:
                repo = previous
        if info is None:
            if args.existing or args.check:
                raise RuntimeError(f"Cannot find {repo} using this login. Verify the Space and token permissions.") from None
            create_renderer_space(api, repo, get_token(), {"t4": T4_SMALL, "zerogpu": ZERO_GPU}.get(args.hardware))
            info = retry_connection(lambda: api.space_info(repo, timeout=12))
    runtime = info.runtime or retry_connection(lambda: api.get_space_runtime(repo))
    hardware = runtime.requested_hardware or runtime.hardware
    if (not info.private or info.sdk != "gradio"
            or not hardware or hardware.startswith("cpu-")):
        raise RuntimeError(f"{repo} must be a private Gradio Space. Select your GPU tier or ZeroGPU at "
                           f"https://huggingface.co/spaces/{repo}/settings and rerun setup.")
    files = {entry.rfilename for entry in info.siblings or []}
    if files - set(FILES) - {".gitattributes"}:
        raise RuntimeError(f"{repo} contains other files. Setup stopped before uploading.")
    print(f"{repo} is private on {hardware}. Revision {info.sha}, status {runtime.stage}.", flush=True)
    if args.smoke:
        smoke_test(repo, dedicated=hardware != ZERO_GPU)
        return
    if args.check:
        return
    worker_dir = DEPLOY_DIR / ("zerogpu" if (runtime.requested_hardware or runtime.hardware) == ZERO_GPU else "space")
    commit = api.create_commit(
        repo_id=repo, repo_type="space", parent_commit=info.sha,
        operations=[CommitOperationAdd(path_in_repo=name, path_or_fileobj=worker_dir / name) for name in FILES],
        commit_message="Add Audio8 voice cloning to the Narraneer renderer",
    )
    print(f"Published worker revision {commit.oid}.", flush=True)
    print(f"https://huggingface.co/spaces/{repo}", flush=True)
    if runtime.stage == "PAUSED":
        print("Source updated. This Space is paused; it will build when you resume it in Hugging Face.",
              flush=True)
        return
    deadline = time.monotonic() + 1800
    previous = None
    while time.monotonic() < deadline:
        runtime = retry_connection(lambda: api.get_space_runtime(repo))
        if runtime.stage != previous:
            print(f"Space status: {runtime.stage}", flush=True)
            previous = runtime.stage
        if runtime.stage == "RUNNING" and runtime.hardware == hardware:
            break
        if runtime.stage in ("BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR", "PAUSED"):
            raise RuntimeError("Open the Space logs at the URL above for details.")
        time.sleep(10)
    else:
        raise RuntimeError("Space is still starting. Check the Space logs at the URL above.")
    smoke_test(repo, dedicated=hardware != ZERO_GPU)


if __name__ == "__main__":
    try:
        main()
    except (requests.ConnectionError, requests.Timeout, httpx.TransportError, OSError):
        raise SystemExit("Hugging Face connection failed.\n"
                         "Test from PowerShell: curl.exe -i https://huggingface.co/api/whoami-v2\n"
                         "An HTTP 401 confirms the login endpoint is reachable. Then rerun setup.") from None
    except SetupError as error:
        raise SystemExit(f"{error}\n{error.link}".strip()) from None
