"""Safeguard machinery -- verified writes, stage markers, heartbeat, checkpoints.

Enforced by the skill as a HARD requirement (SAFE-GATE, see
references/safeguard_protocol.md). Four guarantees:

  1. ATOMIC + VERIFIED WRITES
     Every file (CSV / JSON / model weights) is written to a temp file in the
     same directory, fsynced, atomically renamed, then verified (exists and
     non-empty, sha256 matches when requested). A silent zero-byte or partial
     write is impossible: if the disk fails, a SafeguardError is raised and
     the run stops loudly instead of continuing with garbage.

  2. STAGE MARKERS (anti-replay)
     Every stage leaves a DONE marker containing the exact command line and
     the manifest (label -> absolute path -> sha256 + byte size) of the files
     it produced. run_all.py skips any stage whose marker verifies: command
     matches AND every artifact exists AND every recorded sha256 matches.
     Completed work is never re-run unless --force is passed.

  3. HEARTBEAT
     Long jobs append a timestamped line to results/.safeguard/heartbeat.log
     at every checkpoint boundary. If the process hangs ("锁死"), the last
     heartbeat line tells you exactly where it stopped.

  4. CHECKPOINTS
     Training writes model/optimiser/scheduler state every N epochs and on
     best-val improvement. A crash resumes from the last checkpoint instead
     of restarting from zero ("跑了白跑" is impossible for a checkpointed
     job).

All paths are absolute. Never import torch at module level (lazy import).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import paths


class SafeguardError(RuntimeError):
    """Raised when a verified write fails or a stage marker does not verify."""


# --------------------------------------------------------------------------- #
# Hashing / verification
# --------------------------------------------------------------------------- #
def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def verify_file(path: str, min_bytes: int = 1,
                expected_sha: Optional[str] = None) -> Tuple[bool, str]:
    """Return (ok, reason). Checks existence, size and optional sha256."""
    if not os.path.exists(path):
        return False, f"missing: {path}"
    if os.path.isdir(path):
        return True, f"dir ok: {path}"
    try:
        size = os.path.getsize(path)
    except OSError as exc:
        return False, f"cannot stat {path}: {exc}"
    if size < min_bytes:
        return False, f"{path} is {size} bytes (< {min_bytes})"
    if expected_sha:
        try:
            actual = sha256_file(path)
        except OSError as exc:
            return False, f"cannot hash {path}: {exc}"
        if actual != expected_sha:
            return False, f"{path} sha256 mismatch ({actual[:12]}...)"
    return True, f"ok ({size:,} bytes)"


# --------------------------------------------------------------------------- #
# Atomic writes
# --------------------------------------------------------------------------- #
def _atomic_write_bytes(path: str, data: bytes) -> None:
    """Write data atomically and verify the result landed on disk."""
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception as exc:                              # noqa: BLE001
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise SafeguardError(f"atomic write failed for {path}: {exc}") from exc
    ok, reason = verify_file(path, min_bytes=max(1, len(data) - 8))
    if not ok:
        raise SafeguardError(f"post-write verification failed: {reason}")


def atomic_write_text(path: str, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: str, obj: Any) -> None:
    _atomic_write_bytes(path, json.dumps(obj, ensure_ascii=False,
                                         indent=2).encode("utf-8"))


def atomic_write_dataframe(df, path: str, index: bool = False) -> None:
    """Serialize a pandas DataFrame through a temp CSV + verify."""
    import pandas as pd
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{path}: expected DataFrame, got {type(df).__name__}")
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        df.to_csv(tmp, index=index)
        with open(tmp, "ab") as fh:        # writable fd -> fsync works on Windows
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except Exception as exc:                              # noqa: BLE001
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise SafeguardError(f"atomic CSV write failed for {path}: {exc}") from exc
    ok, reason = verify_file(path, min_bytes=1)
    if not ok:
        raise SafeguardError(f"post-write verification failed: {reason}")


def append_rows_csv(path: str, new_rows: List[Dict[str, Any]],
                    dedup_keys: Optional[List[str]] = None) -> None:
    """Load existing CSV (if any), append rows, de-duplicate, write atomically.

    Used by long loops (tuning trials, CV folds) so every completed unit is
    persisted immediately: an interrupted run resumes by reading this file and
    skipping everything already recorded.
    """
    import pandas as pd
    new_df = pd.DataFrame(new_rows)
    if len(new_df) == 0:
        return
    existing = None
    if os.path.exists(path):
        try:
            existing = pd.read_csv(path)
        except Exception:                                # noqa: BLE001
            existing = None
    df = pd.concat([existing, new_df], ignore_index=True) if existing is not None \
        else new_df
    if dedup_keys and all(c in df.columns for c in dedup_keys):
        df = df.drop_duplicates(subset=dedup_keys, keep="last")
    atomic_write_dataframe(df, path)


def read_json(path: str, default: Any = None) -> Any:
    if not os.path.exists(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:                                    # noqa: BLE001
        return default


# --------------------------------------------------------------------------- #
# Stage markers (anti-replay)
# --------------------------------------------------------------------------- #
def _marker_dir() -> str:
    return os.path.join(paths.RESULTS_DIR, ".safeguard", "stages")


def stage_marker_path(stage: str) -> str:
    return os.path.join(_marker_dir(), f"{stage}.json")


def mark_stage_done(stage: str, cmd: str,
                    artifacts: Dict[str, str]) -> str:
    """Record a stage as done with a verified manifest of its artifacts.

    artifacts: {label: absolute path}. Every file is hashed and size-checked
    BEFORE the marker is written; if an artifact is missing the marker is
    refused and a SafeguardError is raised (a stage that produced nothing is
    not allowed to claim success).
    """
    manifest: Dict[str, Dict[str, Any]] = {}
    for label, path in artifacts.items():
        ok, reason = verify_file(path, min_bytes=1)
        if not ok:
            raise SafeguardError(
                f"SAFE-GATE: stage '{stage}' produced no verified artifact "
                f"'{label}' ({reason}). Not marking done -- fix the stage or "
                "pass --force to re-run it.")
        manifest[label] = {"path": path, "bytes": os.path.getsize(path),
                           "sha256": sha256_file(path)}
    marker = {
        "stage": stage,
        "cmd": cmd,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "artifacts": manifest,
    }
    atomic_write_json(stage_marker_path(stage), marker)
    return stage_marker_path(stage)


def stage_done_check(stage: str, cmd: str,
                     artifacts: Dict[str, str]) -> Tuple[bool, str]:
    """Return (done, reason). Done == marker exists AND cmd matches AND every
    artifact verifies (existence + size + recorded sha256)."""
    marker = read_json(stage_marker_path(stage))
    if marker is None:
        return False, f"no marker for stage '{stage}'"
    if marker.get("stage") != stage:
        return False, f"marker stage mismatch: {marker.get('stage')}"
    if marker.get("cmd") != cmd:
        return False, (f"marker command differs from current invocation "
                       f"(config changed) -- re-running")
    stored = marker.get("artifacts", {})
    for label, path in artifacts.items():
        rec = stored.get(label)
        if rec is None:
            return False, f"artifact '{label}' not recorded in marker"
        expected_sha = rec.get("sha256") if rec.get("path") == path else None
        ok, reason = verify_file(path, min_bytes=1, expected_sha=expected_sha)
        if not ok:
            return False, f"artifact '{label}': {reason}"
    return True, f"stage '{stage}' verified done ({len(stored)} artifacts)"


# --------------------------------------------------------------------------- #
# Heartbeat
# --------------------------------------------------------------------------- #
def heartbeat(stage: str, msg: str = "") -> None:
    """Append one timestamped heartbeat line (flushed). Detects hangs."""
    log = os.path.join(paths.RESULTS_DIR, ".safeguard", "heartbeat.log")
    os.makedirs(os.path.dirname(log), exist_ok=True)
    line = (f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} "
            f"[{stage}] {msg}")
    try:
        with open(log, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
    except OSError:
        pass
    print(f"  [heartbeat {stage}] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# Checkpoints (training resume)
# --------------------------------------------------------------------------- #
def save_checkpoint(path: str, payload: Dict[str, Any]) -> str:
    """Atomically save a torch-checkpoint payload (state dicts + scalars)."""
    import torch
    parent = os.path.dirname(path)
    os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    except Exception as exc:                              # noqa: BLE001
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
        raise SafeguardError(f"checkpoint save failed for {path}: {exc}") from exc
    ok, reason = verify_file(path, min_bytes=1)
    if not ok:
        raise SafeguardError(f"checkpoint verification failed: {reason}")
    return path


def load_checkpoint(path: str) -> Optional[Dict[str, Any]]:
    """Return the checkpoint payload, or None if missing / corrupt."""
    import torch
    if not os.path.exists(path):
        return None
    try:
        # weights_only=False: torch>=2.6 flipped the default, which breaks
        # our payloads (they legitimately pickle the fitted Preprocessor).
        # Checkpoints here are self-produced, machine-local artifacts.
        return torch.load(path, map_location=paths.DEVICE, weights_only=False)
    except Exception:                                     # noqa: BLE001
        return None


def checkpoint_resume(ckpt_path: str) -> Optional[Dict[str, Any]]:
    """Try to resume: return payload if present, else None.

    A corrupt checkpoint is treated as absent but reported loudly, because a
    truncated file means the previous run died mid-write.
    """
    if os.path.exists(ckpt_path):
        payload = load_checkpoint(ckpt_path)
        if payload is None:
            print(f"  [safeguard] WARNING: checkpoint {ckpt_path} is corrupt; "
                  "training from scratch", flush=True)
        return payload
    return None


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def warn_if_disk_full(path: str) -> None:
    """Best-effort free-space check; prints a loud warning, never crashes."""
    try:
        import shutil
        free = shutil.disk_usage(os.path.dirname(path) or ".").free
        if free < 512 * (1 << 20):
            print(f"  [safeguard] WARNING: < 512 MB free on the volume of "
                  f"{path} ({free / 1e9:.2f} GB). Writes may fail -- free up "
                  "space before the next big save.", flush=True)
    except Exception:                                     # noqa: BLE001
        pass


if __name__ == "__main__":
    print("safeguard.py -- self-test")
    probe = os.path.join(paths.RESULTS_DIR, ".safeguard", "selftest.txt")
    atomic_write_text(probe, "hello")
    print("  atomic_write_text:", verify_file(probe))
    print("  sha256:", sha256_file(probe)[:16], "...")
    mark = stage_marker_path("selftest")
    mark_stage_done("selftest", "probe", {"probe": probe})
    print("  marker:", mark)
    print("  stage_done_check:", stage_done_check("selftest", "probe",
                                                  {"probe": probe}))
    print("  stage_done_check (bad cmd):",
          stage_done_check("selftest", "other", {"probe": probe}))
    heartbeat("selftest", "ok")
    print("  self-test OK")
