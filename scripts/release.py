"""Validate release tags, publish tested artifacts, and prepare Pages downloads."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


REPOSITORY = os.environ.get("GITHUB_REPOSITORY", "asparks1987/Narraneer")
RELEASES = f"https://github.com/{REPOSITORY}/releases"
VERSION = re.compile(r"(0|[1-9][0-9]{0,2})\.(0|[1-9][0-9]{0,2})\.(0|[1-9][0-9]{0,4})")
RELEASE_MARKER = re.compile(r"^<!-- (?:narraneer|kokorohf)-release commit:([0-9a-f]{40}) -->$", re.MULTILINE)


def version_parts(version):
    match = VERSION.fullmatch(version)
    if not match:
        raise ValueError(f"Expected MAJOR.MINOR.PATCH, got {version!r}.")
    parts = tuple(map(int, match.groups()))
    if any(value > limit for value, limit in zip(parts, (255, 255, 65535))):
        raise ValueError(f"{version} exceeds Windows Installer's version limits.")
    return parts


def tag_version(tag):
    if not tag.startswith("v"):
        raise ValueError("Release tags must start with v.")
    version = tag[1:]
    version_parts(version)
    return version


def command(*args):
    return subprocess.check_output(args, text=True, encoding="utf-8").strip()


def api(endpoint, *args):
    return json.loads(command("gh", "api", f"repos/{REPOSITORY}/{endpoint}", *args))


def published_versions(releases):
    versions = []
    for release in releases:
        if release["draft"]:
            continue
        try:
            version = version_parts(tag_version(release["tag_name"]))
        except ValueError:
            continue
        versions.append((version, release))
    return sorted(versions, key=lambda entry: entry[0], reverse=True)


def get_releases():
    return [release for page in api("releases", "--paginate", "--slurp") for release in page]


def asset_names(tag, product="Narraneer"):
    msi = f"{product}-{tag_version(tag)}-win-x64.msi"
    return msi, msi + ".sha256"


def has_assets(release):
    names = {asset["name"] for asset in release["assets"] if asset["state"] == "uploaded" and asset["size"] > 0}
    return set(asset_names(release["tag_name"])) <= names


def release_marker(commit):
    return f"<!-- narraneer-release commit:{commit} -->"


def release_candidate(releases, tag, commit):
    matches = [release for release in releases if release["tag_name"] == tag]
    if len(matches) > 1:
        raise ValueError(f"Multiple releases use {tag}.")
    existing = matches[0] if matches else None
    if existing:
        if not existing["draft"]:
            marker = RELEASE_MARKER.search(existing["body"] or "")
            target = marker[1] if marker else (existing.get("target_commitish") or "")
            if re.fullmatch(r"[0-9a-f]{40}", target) and target != commit:
                raise ValueError(f"{tag} was published from a different commit.")
            if existing["prerelease"] and has_assets(existing):
                return existing
            raise ValueError(f"{tag} already has a conflicting published release.")
        if not existing["prerelease"] or release_marker(commit) not in (existing["body"] or "").splitlines():
            raise ValueError(f"{tag} already has a draft that does not belong to this release run.")
    published = published_versions(releases)
    if published and version_parts(tag_version(tag)) <= published[0][0]:
        raise ValueError(f"{tag} must be newer than published version {published[0][1]['tag_name']}.")
    return existing


def remote_tag_commit(tag):
    ref = f"refs/tags/{tag}"
    rows = command("git", "ls-remote", "origin", ref, ref + "^{}")
    refs = {name: sha for sha, name in (row.split() for row in rows.splitlines())}
    return refs.get(ref + "^{}") or refs.get(ref)


def verify_tag(tag, commit):
    tag_version(tag)
    if remote_tag_commit(tag) != commit:
        raise ValueError(f"The remote tag {tag} no longer points to {commit}.")
    if not is_ancestor(commit, "origin/main"):
        raise ValueError(f"The tagged commit {commit} is outside origin/main history.")


def is_ancestor(older, newer):
    result = subprocess.run(("git", "merge-base", "--is-ancestor", older, newer), check=False)
    if result.returncode not in (0, 1):
        result.check_returncode()
    return result.returncode == 0


def prepare():
    commit = command("git", "rev-parse", f"{os.environ['GITHUB_SHA']}^{{commit}}")
    build = True
    if os.environ["GITHUB_EVENT_NAME"] == "push":
        tag = os.environ["GITHUB_REF_NAME"]
        version = tag_version(tag)
        verify_tag(tag, commit)
        existing = release_candidate(get_releases(), tag, commit)
        build = existing is None or existing["draft"]
        if not build:
            print(f"{tag} is already published with both installer assets.")
    else:
        version = os.environ.get("REQUESTED_VERSION") or "0.0.0"
        version_parts(version)
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as output:
        output.write(f"commit={commit}\nversion={version}\nbuild={str(build).lower()}\n")


def asset_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checked_artifacts(tag, directory):
    msi, checksum = (directory / name for name in asset_names(tag))
    digest = asset_digest(msi)
    if checksum.read_text(encoding="ascii").splitlines() != [f"{digest}  {msi.name}"]:
        raise ValueError(f"Checksum verification failed for {msi.name}.")
    return {msi.name: digest, checksum.name: asset_digest(checksum)}


def create_draft(tag, commit, releases, directory):
    base = None
    for _, release in published_versions(releases):
        previous = release["tag_name"]
        if is_ancestor(f"refs/tags/{previous}", commit):
            base = previous
            break
    args = ["-f", f"tag_name={tag}", "-f", f"target_commitish={commit}"]
    if base:
        args.extend(("-f", f"previous_tag_name={base}"))
    generated = api("releases/generate-notes", "--method", "POST", *args)["body"]
    revision = f"refs/tags/{base}..{commit}" if base else commit
    commits = command("git", "log", "--first-parent", "--format=- %h %s", revision, "--")
    notes = directory / "release-notes.md"
    notes.write_text(
        f"{release_marker(commit)}\n\n"
        "Unsigned Windows 11 x64 installer. Verify the MSI using the attached SHA-256 checksum. "
        "Install into Program Files with administrator approval. If switching from a per-user "
        "installer, uninstall it first. Your user profile and projects stay on disk.\n\n"
        f"{generated.strip()}\n\n## Commits since {base or 'the start of the project'}\n\n"
        f"{commits or 'No additional commits.'}\n",
        encoding="utf-8",
    )
    command("gh", "release", "create", tag, "--repo", REPOSITORY, "--verify-tag",
            "--draft", "--prerelease", "--title", f"Narraneer {tag_version(tag)} Windows beta",
            "--notes-file", str(notes))
    # Drafts can take a moment to appear in GitHub's release list.
    for attempt in range(5):
        draft = release_candidate(get_releases(), tag, commit)
        if draft:
            return draft
        if attempt < 4:
            time.sleep(2)
    return None


def upload_artifacts(draft, tag, directory, digests):
    assets = {asset["name"]: asset for asset in draft["assets"]}
    if assets.keys() - digests.keys():
        raise ValueError(f"{tag} draft contains unexpected release assets.")
    for name, digest in digests.items():
        asset = assets.get(name)
        if asset and asset["state"] == "starter" and asset["size"] == 0:
            command("gh", "api", "--method", "DELETE", f"repos/{REPOSITORY}/releases/assets/{asset['id']}")
            asset = None
        if not asset:
            command("gh", "release", "upload", tag, str(directory / name), "--repo", REPOSITORY)
        elif asset["state"] != "uploaded" or asset.get("digest") != f"sha256:{digest}":
            raise ValueError(f"{name} in the draft differs from this build. Rerun the failed publish job with the original artifacts.")


def publish(tag, commit, directory):
    verify_tag(tag, commit)
    releases = get_releases()
    existing = release_candidate(releases, tag, commit)
    if existing and not existing["draft"]:
        print(f"{tag} is already published with both installer assets.")
        return
    digests = checked_artifacts(tag, directory)
    draft = existing or create_draft(tag, commit, releases, directory)
    if not draft or not draft["draft"]:
        raise ValueError(f"Could not locate the new private draft for {tag}.")
    upload_artifacts(draft, tag, directory, digests)
    verify_tag(tag, commit)
    ready = release_candidate(get_releases(), tag, commit)
    if not ready or not ready["draft"] or ready["id"] != draft["id"]:
        raise ValueError(f"The draft for {tag} changed during upload.")
    uploaded = {asset["name"]: asset.get("digest") for asset in ready["assets"] if asset["state"] == "uploaded"}
    if uploaded != {name: f"sha256:{digest}" for name, digest in digests.items()}:
        raise ValueError(f"Uploaded assets for {tag} do not match the tested files.")
    print(command("gh", "release", "edit", tag, "--repo", REPOSITORY, "--verify-tag", "--draft=false", "--prerelease"))


def page_downloads(releases):
    for _, release in published_versions(releases):
        tag = release["tag_name"]
        assets = {asset["name"] for asset in release["assets"] if asset["state"] == "uploaded" and asset["size"] > 0}
        if has_assets(release):
            msi, checksum = asset_names(tag)
        else:
            msi, checksum = asset_names(tag, "KokoroHF")
            if not {msi, checksum} <= assets:
                continue
        return {
            "installer": f"{RELEASES}/download/{tag}/{msi}",
            "checksum": f"{RELEASES}/download/{tag}/{checksum}",
            "notes": f"{RELEASES}/tag/{tag}",
        }
    return None


def render_pages(source, destination, downloads):
    shutil.copytree(source, destination)
    if downloads is None:
        for name in ("index.html", "install.html"):
            path = destination / name
            html = path.read_text(encoding="utf-8")
            html = re.sub(r'<a\b[^>]*data-release-link="(?:installer|checksum)"[^>]*>[^<]*</a>',
                          "", html)
            message = '<p>The Windows installer will appear here after the first release.</p>'
            marker = '<div class="book-actions" id="install">' if name == "index.html" else '<main'
            if name == "index.html":
                html = html.replace(marker, marker + message, 1)
            else:
                html = re.sub(r'(<main\b[^>]*>)', lambda match: match[1] + message, html, count=1)
            path.write_text(html, encoding="utf-8")
        return
    for name, markers in (("index.html", ("installer", "notes")), ("install.html", ("installer", "checksum", "notes"))):
        path = destination / name
        html = path.read_text(encoding="utf-8")
        for marker in markers:
            html, count = re.subn(
                rf'(data-release-link="{marker}" href=")[^"]*(")',
                lambda match: match[1] + downloads[marker] + match[2],
                html,
            )
            if count != 1:
                raise ValueError(f"Expected one {marker} link in {name}, found {count}.")
        path.write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    subcommands.add_parser("prepare")
    publish_command = subcommands.add_parser("publish")
    publish_command.add_argument("tag")
    publish_command.add_argument("commit")
    publish_command.add_argument("artifacts", type=Path)
    pages_command = subcommands.add_parser("pages")
    pages_command.add_argument("source", type=Path)
    pages_command.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "publish":
        publish(args.tag, args.commit, args.artifacts)
    else:
        downloads = page_downloads(get_releases())
        if downloads is not None:
            for kind in ("installer", "checksum"):
                subprocess.run(("curl", "--fail", "--silent", "--show-error", "--location", "--head",
                                "--output", os.devnull, downloads[kind]), check=True)
        render_pages(args.source, args.destination, downloads)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
