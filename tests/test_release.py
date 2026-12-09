import copy
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts import release


COMMIT = "a" * 40
DOCS = Path(__file__).resolve().parents[1] / "docs"


def github_release(tag, *, draft=False, assets=()):
    return {
        "id": 1, "tag_name": tag, "draft": draft, "prerelease": True,
        "body": release.release_marker(COMMIT) if draft else "",
        "assets": [{"name": name, "state": "uploaded", "size": 1} for name in assets],
    }


class ReleaseTests(unittest.TestCase):
    def test_version_validation(self):
        self.assertEqual(release.tag_version("v255.255.65535"), "255.255.65535")
        for invalid in ("4.0.3", "v4.0", "v04.0.3", "v4.0.3-beta", "v256.0.0", "v4.0.65536"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                release.tag_version(invalid)

    def test_tag_must_match_remote_and_be_on_main(self):
        with patch.object(release, "remote_tag_commit", return_value="b" * 40):
            with self.assertRaisesRegex(ValueError, "no longer points"):
                release.verify_tag("v4.0.3", COMMIT)
        with patch.object(release, "remote_tag_commit", return_value=COMMIT):
            with patch.object(release, "is_ancestor", return_value=False):
                with self.assertRaisesRegex(ValueError, "outside origin/main"):
                    release.verify_tag("v4.0.3", COMMIT)

    def test_preview_resolves_version_without_reading_releases(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "output"
            with patch.dict(os.environ, {"GITHUB_SHA": COMMIT, "GITHUB_EVENT_NAME": "workflow_dispatch",
                                         "GITHUB_OUTPUT": str(output), "REQUESTED_VERSION": ""}):
                with patch.object(release, "command", return_value=COMMIT):
                    with patch.object(release, "get_releases") as published:
                        release.prepare()
            self.assertEqual(output.read_text(), f"commit={COMMIT}\nversion=0.0.0\nbuild=true\n")
            published.assert_not_called()

    def test_checks_for_old_versions_and_conflicting_releases(self):
        tag = "v4.0.3"
        existing = github_release(tag, assets=release.asset_names(tag))
        self.assertIs(release.release_candidate([existing], tag, COMMIT), existing)
        with self.assertRaisesRegex(ValueError, "must be newer"):
            release.release_candidate([existing], "v4.0.2", COMMIT)
        with self.assertRaisesRegex(ValueError, "conflicting published"):
            release.release_candidate([github_release(tag)], tag, COMMIT)
        with self.assertRaisesRegex(ValueError, "does not belong"):
            release.release_candidate([github_release(tag, draft=True)], tag, "b" * 40)
        existing["body"] = release.release_marker(COMMIT)
        with self.assertRaisesRegex(ValueError, "published from a different commit"):
            release.release_candidate([existing], tag, "b" * 40)

    def test_draft_notes_include_github_summary_and_direct_commits(self):
        tag = "v4.0.3"
        base = github_release("v4.0.2")
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            with patch.object(release, "api", return_value={"body": "## GitHub summary"}) as api:
                with patch.object(release, "is_ancestor", return_value=True):
                    with patch.object(release, "command", side_effect=["- abc123 Fix direct push", ""]):
                        with patch.object(release, "get_releases", return_value=[github_release(tag, draft=True)]):
                            release.create_draft(tag, COMMIT, [base], directory)
            self.assertIn("previous_tag_name=v4.0.2", api.call_args.args)
            notes = (directory / "release-notes.md").read_text(encoding="utf-8")
            self.assertIn("## GitHub summary", notes)
            self.assertIn("## Commits since v4.0.2\n\n- abc123 Fix direct push", notes)

    def test_failed_upload_resumes_and_published_rerun_is_a_noop(self):
        tag = "v4.0.3"
        draft = github_release(tag, draft=True)
        msi, checksum = release.asset_names(tag)
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / msi).write_bytes(b"MSI fixture")
            digest = release.asset_digest(directory / msi)
            (directory / checksum).write_text(f"{digest}  {msi}\n", encoding="ascii")
            digests = release.checked_artifacts(tag, directory)
            uploads = []
            fail_checksum = True

            def github_command(*args):
                nonlocal fail_checksum
                if args[:3] == ("gh", "release", "upload"):
                    name = Path(args[4]).name
                    uploads.append(name)
                    if name == checksum and fail_checksum:
                        fail_checksum = False
                        raise subprocess.CalledProcessError(1, args)
                    draft["assets"].append({"name": name, "state": "uploaded", "size": 1,
                                            "digest": f"sha256:{digests[name]}"})
                else:
                    self.assertEqual(args[:3], ("gh", "release", "edit"))
                    draft["draft"] = False
                return ""

            with patch.object(release, "verify_tag"):
                with patch.object(release, "get_releases", side_effect=lambda: [copy.deepcopy(draft)]):
                    with patch.object(release, "command", side_effect=github_command):
                        with self.assertRaises(subprocess.CalledProcessError):
                            release.publish(tag, COMMIT, directory)
                        self.assertTrue(draft["draft"])
                        release.publish(tag, COMMIT, directory)
                        release.publish(tag, COMMIT, directory)
            self.assertFalse(draft["draft"])
            self.assertEqual(uploads, [msi, checksum, checksum])

    def test_mismatched_artifact_does_not_replace_an_existing_draft_asset(self):
        tag = "v4.0.3"
        msi, _ = release.asset_names(tag)
        draft = github_release(tag, draft=True, assets=[msi])
        draft["assets"][0]["digest"] = "sha256:old"
        with patch.object(release, "command") as command:
            with self.assertRaisesRegex(ValueError, "differs from this build"):
                release.upload_artifacts(draft, tag, Path(), {msi: "new"})
        command.assert_not_called()

    def test_pages_can_publish_before_the_first_installer(self):
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / "site"
            release.render_pages(DOCS, destination, release.page_downloads([]))
            for name in ("index.html", "install.html"):
                html = (destination / name).read_text(encoding="utf-8")
                self.assertIn("after the first release", html)
                self.assertNotIn('data-release-link="installer"', html)

    def test_pages_uses_highest_complete_prerelease(self):
        tag = "v4.0.10"
        published = [
            github_release("v4.0.12", draft=True, assets=release.asset_names("v4.0.12")),
            github_release("v4.0.11", assets=["other.msi"]),
            github_release("v4.0.9", assets=release.asset_names("v4.0.9")),
            github_release(tag, assets=release.asset_names(tag)),
        ]
        downloads = release.page_downloads(published)
        self.assertTrue(downloads["installer"].endswith(f"/{tag}/{release.asset_names(tag)[0]}"))
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / "site"
            release.render_pages(DOCS, destination, downloads)
            self.assertIn(downloads["installer"], (destination / "index.html").read_text(encoding="utf-8"))
            install = (destination / "install.html").read_text(encoding="utf-8")
            for url in downloads.values():
                self.assertIn(url, install)


if __name__ == "__main__":
    unittest.main()
