"""serve/test_gpu_unlock.py - the RTX 30 unlock status: what the probe's figure means, when it runs, what is kept, and
that nothing it does can stop a start.  A fake nvidia-smi and a fake probe; no GPU.

    python -m unittest serve.test_gpu_unlock -v
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import gpu_unlock as G  # noqa: E402

CARDS = "0, GPU-p40a, 580.1, 6.1\n1, GPU-3090, 580.1, 8.6\n2, GPU-p40b, 580.1, 6.1\n"


class Fake:
    """subprocess.run: nvidia-smi's two questions and the probe."""
    def __init__(self, probe="UNLOCK ops=251.9 clock_mhz=648\n", busy="", cards=CARDS, rc=0):
        self.probe, self.busy, self.cards, self.rc, self.ran = probe, busy, cards, rc, []

    def __call__(self, cmd, **kw):
        assert kw.get("timeout"), "every call needs a timeout"
        if "--query-gpu=index,uuid,driver_version,compute_cap" in cmd:
            return self.answer(cmd, self.cards)
        if any(str(c).startswith("--query-compute-apps") for c in cmd):
            return self.answer(cmd, self.busy)
        self.ran.append((cmd, kw))
        if isinstance(self.probe, BaseException):
            raise self.probe
        return subprocess.CompletedProcess(cmd, self.rc, self.probe, "")

    @staticmethod
    def answer(cmd, out):
        if isinstance(out, BaseException):
            raise out
        return subprocess.CompletedProcess(cmd, 0, out, "")


class Unlock(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.exe = self.dir / "maya-unlock-probe"
        self.exe.write_text("")
        self.cache = self.dir / "data" / "gpu-unlock.json"

    def tearDown(self):
        self.tmp.cleanup()

    def status(self, run, gpus=(0, 1, 2), boot="b1", exe=None):
        return G.status(list(gpus), exe or self.exe, self.cache, env={"LD_LIBRARY_PATH": "/x"}, run=run, boot=boot)

    def test_what_the_figure_means(self):
        for ops, want in ((251.9, "unlocked"), (160, "unlocked"), (159.9, "unknown"), (135.1, "unknown"),
                          (135, "locked"), (128, "locked"), (90, "locked"), (89.9, "unknown"), (0, "unknown"),
                          (300, "unknown"), (float("nan"), "unknown")):
            with self.subTest(ops=ops):
                self.assertEqual(G.verdict(ops), want)

    def test_only_the_rtx_30_card_is_measured(self):
        f = Fake()
        self.assertEqual(self.status(f), {"1": {"state": "unlocked", "ops": 251.9}})
        self.assertEqual(len(f.ran), 1)
        cmd, kw = f.ran[0]
        self.assertEqual(cmd, [str(self.exe)])
        self.assertEqual((kw["env"]["CUDA_VISIBLE_DEVICES"], kw["env"]["LD_LIBRARY_PATH"]), ("GPU-3090", "/x"))
        self.assertLessEqual(kw["timeout"], 15)

    def test_a_card_the_model_does_not_use_is_left_alone(self):
        f = Fake()
        self.assertEqual((self.status(f, gpus=(0, 2)), f.ran), ({}, []))

    def test_kept_until_boot_card_or_driver_changes(self):
        self.status(Fake())
        again = Fake()
        self.assertEqual(self.status(again)["1"]["state"], "unlocked")
        self.assertEqual(again.ran, [])
        for kw, cards in (({"boot": "b2"}, CARDS), ({}, CARDS.replace("580.1", "590.2")),
                          ({}, CARDS.replace("GPU-3090", "GPU-other"))):
            with self.subTest(kw=kw, cards=cards):
                f = Fake("UNLOCK ops=120.0 clock_mhz=1500\n", cards=cards)
                self.assertEqual(self.status(f, **kw)["1"]["state"], "locked")
                self.assertEqual(len(f.ran), 1)

    def test_no_boot_id_is_never_kept(self):
        self.status(Fake(), boot=None)
        f = Fake()
        self.status(f, boot=None)
        self.assertEqual(len(f.ran), 1)

    def test_failures_are_unknown_and_not_kept(self):
        bad = (Fake(subprocess.TimeoutExpired("p", 15)), Fake(OSError("no")), Fake("garbage"), Fake(""), Fake(rc=1),
               Fake("UNLOCK ops=abc clock_mhz=1\n"), Fake(busy="4242\n"))
        for f in bad:
            with self.subTest(probe=f.probe, busy=f.busy):
                self.assertEqual(self.status(f)["1"], {"state": "unknown", "ops": None})
                self.assertFalse(self.cache.exists())
        self.assertEqual(bad[-1].ran, [])                               # (a busy card is not measured)

    def test_missing_probe(self):
        # (Windows, Docker or another engine's build alone: no probe there, so nothing is said rather than "unknown")
        self.assertEqual(self.status(Fake(), exe=self.dir / "none"), {})

    def test_no_nvidia_smi_or_odd_answers(self):
        for cards in (OSError("no"), subprocess.TimeoutExpired("n", 10), "", "nonsense\n", "1, GPU-3090, 580.1, [N/A]\n"):
            with self.subTest(cards=cards):
                self.assertEqual(self.status(Fake(cards=cards)), {})

    def test_a_damaged_cache_is_measured_again(self):
        self.cache.parent.mkdir()
        for text in ("{", "[]", json.dumps({"GPU-3090": 5}), json.dumps({"GPU-3090": {"boot": "b1", "driver": "580.1"}})):
            with self.subTest(text=text):
                self.cache.write_text(text)
                self.assertEqual(self.status(Fake())["1"]["state"], "unlocked")

    def test_a_cache_that_cannot_be_written_does_not_matter(self):
        (self.dir / "data").write_text("a file, not a folder")
        self.assertEqual(self.status(Fake())["1"]["state"], "unlocked")


if __name__ == "__main__":
    unittest.main()
