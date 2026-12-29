"""serve/test_build_info.py - which repository, branch and commit this folder runs, and whether that is a fork (the
sidebar's "Fork" label and About's Build row).  Real git folders, no network.

    python -m unittest serve.test_build_info -v
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import update as U  # noqa: E402


class BuildInfo(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve() / "maya"
        self.root.mkdir()

    def tearDown(self):
        self.tmp.cleanup()

    def git(self, *a):
        return subprocess.run(["git", "-C", str(self.root), "-c", "user.name=t", "-c", "user.email=t@example.com", *a],
                              check=True, capture_output=True, text=True).stdout.strip()

    def repo(self, origin):
        self.git("init", "-q", "-b", "p40-3090")
        self.git("commit", "-q", "--allow-empty", "-m", "x")
        if origin:
            self.git("remote", "add", "origin", origin)

    def test_fork(self):
        for url in ("https://github.com/autemetry-james/project-maya.git", "git@github.com:autemetry-james/project-maya.git"):
            with self.subTest(url=url):
                self.root = Path(self.tmp.name).resolve() / f"r{len(url)}"
                self.root.mkdir()
                self.repo(url)
                self.assertEqual(U.build_info(self.root), {
                    "repo": "autemetry-james/project-maya", "url": "https://github.com/autemetry-james/project-maya",
                    "branch": "p40-3090", "commit": self.git("rev-parse", "--short=8", "HEAD"), "fork": True})

    def test_official_is_not_a_fork(self):
        self.repo("https://github.com/mw00/project-maya.git")
        got = U.build_info(self.root)
        self.assertEqual((got["repo"], got["fork"]), ("mw00/project-maya", False))

    def test_detached_commit_has_no_branch(self):
        self.repo("https://github.com/a/project-maya.git")
        self.git("checkout", "-q", "--detach")
        got = U.build_info(self.root)
        self.assertIsNone(got["branch"])
        self.assertTrue(got["fork"] and got["commit"])

    def test_custom_or_missing_remote_gives_nothing(self):
        self.repo(None)
        self.assertIsNone(U.build_info(self.root))
        self.git("remote", "add", "origin", "https://git.example.com/a/project-maya.git")
        self.assertIsNone(U.build_info(self.root))

    def test_credentials_never_come_out(self):
        self.repo("https://user:s3cret@github.com/a/project-maya.git")
        self.assertNotIn("s3cret", json.dumps(U.build_info(self.root)))

    def test_archive_inside_another_repository_is_not_that_repository(self):
        self.repo("https://github.com/a/other.git")
        inner = self.root / "unpacked"
        inner.mkdir()
        self.assertIsNone(U.build_info(inner))

    def test_folder_names_in_any_encoding(self):
        # (git prints paths as UTF-8 bytes whatever Python's own encoding is: a Windows user folder with an accent)
        import os
        for name in (b"\xc3\x81lvaro", b"odd-\xff"):
            with self.subTest(name=name):
                self.root = Path(os.fsdecode(os.fsencode(Path(self.tmp.name).resolve()) + b"/" + name))
                self.root.mkdir()
                self.repo("https://github.com/a/project-maya.git")
                real = subprocess.run
                with mock.patch.object(U.subprocess, "run", side_effect=lambda *a, **k: real(
                        *a, **({"encoding": "ascii", **k} if k.get("text") else k))):
                    self.assertEqual((U.build_info(self.root) or {}).get("repo"), "a/project-maya")

    def test_nothing_unexpected_stops_the_server(self):
        self.repo("https://github.com/a/project-maya.git")
        with mock.patch.object(U, "git", side_effect=AttributeError("stdout is None")):
            self.assertIsNone(U.build_info(self.root))

    def test_no_git(self):
        self.assertIsNone(U.build_info(self.root))                      # not a repository
        for e in (FileNotFoundError("git"), subprocess.TimeoutExpired("git", 10)):
            with mock.patch.object(U.subprocess, "run", side_effect=e):
                self.assertIsNone(U.build_info(self.root))


if __name__ == "__main__":
    unittest.main()
