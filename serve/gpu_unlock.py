"""Is an RTX 30 card's tensor-core unlock (https://github.com/Zagitta/gpu-unlock) in effect?  Measured, not guessed: the
module being loaded does not say that it worked, and the kernel log that does needs extra privileges.

`maya-unlock-probe` (tools/unlock_probe.cpp) times BF16 matrix products and divides by the card's clock: a locked card does
at most 128 operations per clock and tensor core with FP32 sums, an unlocked one up to 256, whatever its power limit.  It
runs before the engine loads (the card is free then) and its answer is kept until the PC restarts or the card or driver
changes.  Nothing here stops a start: whatever goes wrong is "unknown"."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

PROBE = "maya-unlock-probe.exe" if os.name == "nt" else "maya-unlock-probe"
PROBE_TIMEOUT = 15.0
SMI_TIMEOUT = 10.0
UNLOCKED_FROM, LOCKED_FROM, LOCKED_TO = 160.0, 90.0, 135.0
MOST = 290.0                        # (256 is the hardware's limit: far past it the clock was misread)
_FAILED = (OSError, subprocess.SubprocessError, ValueError)


def verdict(ops: float) -> str:
    if UNLOCKED_FROM <= ops <= MOST:
        return "unlocked"
    if LOCKED_FROM <= ops <= LOCKED_TO:
        return "locked"
    return "unknown"


def boot_id() -> str | None:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip() or None
    except (OSError, ValueError):
        return None


def _smi(run, *args) -> list[list[str]]:
    r = run(["nvidia-smi", *args, "--format=csv,noheader"], capture_output=True, text=True, timeout=SMI_TIMEOUT,
            stdin=subprocess.DEVNULL)
    return [[x.strip() for x in ln.split(",")] for ln in r.stdout.splitlines() if ln.strip()] if r.returncode == 0 else []


def _measure(run, exe: Path, uuid: str, env: dict) -> float | None:
    if _smi(run, "-i", uuid, "--query-compute-apps=pid"):
        return None
    r = run([str(exe)], capture_output=True, text=True, timeout=PROBE_TIMEOUT, stdin=subprocess.DEVNULL,
            env={**env, "CUDA_VISIBLE_DEVICES": uuid})
    line = next((ln.split() for ln in r.stdout.splitlines() if ln.startswith("UNLOCK ")), None)
    if r.returncode != 0 or line is None:
        return None
    return float(dict(x.split("=", 1) for x in line[1:])["ops"])


def _kept(cache: Path) -> dict:
    try:
        d = json.loads(cache.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def status(gpus: list[int], exe: Path, cache: Path, env: dict | None = None, run=subprocess.run,
           boot: str | None = None) -> dict:
    """{"<nvidia-smi number>": {"state": "unlocked" | "locked" | "unknown", "ops": a figure or None}} of the RTX 30 cards
    among `gpus` ([] = every card)."""
    env = dict(os.environ if env is None else env)
    out: dict = {}
    if not Path(exe).is_file():         # (Windows, or a build without it: nothing to say)
        return out
    try:
        rows = _smi(run, "--query-gpu=index,uuid,driver_version,compute_cap")
    except _FAILED:
        return out
    kept = _kept(cache)
    for row in rows:
        if len(row) != 4 or not row[0].isdigit() or row[3] != "8.6" or (gpus and int(row[0]) not in gpus):
            continue
        index, uuid, driver, _ = row
        old = kept.get(uuid)
        if boot and isinstance(old, dict) and (old.get("boot"), old.get("driver")) == (boot, driver) and \
                isinstance(old.get("ops"), (int, float)) and verdict(old["ops"]) != "unknown":
            out[index] = {"state": verdict(old["ops"]), "ops": old["ops"]}
            continue
        try:
            ops = _measure(run, Path(exe), uuid, env)
        except (*_FAILED, KeyError):
            ops = None
        state = verdict(ops) if ops is not None else "unknown"
        out[index] = {"state": state, "ops": ops if state != "unknown" else None}
        if boot and state != "unknown":
            kept[uuid] = {"boot": boot, "driver": driver, "ops": ops}
            try:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps(kept, indent=1) + "\n", encoding="utf-8")
            except OSError:
                pass
    return out
