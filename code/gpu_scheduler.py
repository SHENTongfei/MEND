"""Cross-process CUDA admission control for training and local vision jobs."""

from __future__ import annotations

import argparse
import atexit
import errno
import json
import os
import socket
import subprocess
import tempfile
import time
import uuid
from pathlib import Path


LOCK_PATH = Path(
    os.environ.get(
        "SCI_GPU_LOCK_PATH",
        str(Path(tempfile.gettempdir()) / "codex-cuda-exclusive.lock"),
    )
)
_LEASE_TOKEN: str | None = None


def _creation_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def probe_gpus() -> list[dict[str, int | str]]:
    """Return live NVIDIA memory and utilization data without opening CUDA."""
    command = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
        creationflags=_creation_flags(),
    )
    rows: list[dict[str, int | str]] = []
    for line in completed.stdout.splitlines():
        if not line.strip():
            continue
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 6:
            continue
        rows.append(
            {
                "index": int(parts[0]),
                "name": parts[1],
                "total_mb": int(parts[2]),
                "used_mb": int(parts[3]),
                "free_mb": int(parts[4]),
                "util_pct": int(parts[5]),
            }
        )
    if not rows:
        raise RuntimeError("nvidia-smi returned no GPU rows")
    return rows


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError as exc:
        return not (
            exc.errno == errno.ESRCH
            or getattr(exc, "winerror", None) in {87, 1168}
        )
    return True


def _read_owner() -> dict:
    try:
        return json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _try_acquire_lock(task_name: str) -> tuple[bool, dict]:
    global _LEASE_TOKEN
    if _LEASE_TOKEN is not None:
        return True, _read_owner()

    token = uuid.uuid4().hex
    owner = {
        "pid": os.getpid(),
        "token": token,
        "task": task_name,
        "host": socket.gethostname(),
        "created_at": time.time(),
    }
    LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(str(LOCK_PATH), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        current = _read_owner()
        pid = int(current.get("pid", -1)) if current else -1
        age_s = time.time() - LOCK_PATH.stat().st_mtime
        if (current and not _pid_is_alive(pid)) or (not current and age_s > 300):
            try:
                LOCK_PATH.unlink()
            except FileNotFoundError:
                pass
            return False, {"stale_lock_removed": True, **current}
        return False, current

    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        json.dump(owner, handle)
        handle.flush()
        os.fsync(handle.fileno())
    _LEASE_TOKEN = token
    return True, owner


def gpu_unlock(*_args, **_kwargs) -> None:
    """Release this process's global CUDA lease if one is held."""
    global _LEASE_TOKEN
    if _LEASE_TOKEN is None:
        return
    owner = _read_owner()
    if owner.get("token") == _LEASE_TOKEN:
        try:
            LOCK_PATH.unlink()
        except FileNotFoundError:
            pass
    _LEASE_TOKEN = None


atexit.register(gpu_unlock)


def ensure_gpu(
    required_mb: int = 0,
    min_mb: int = 0,
    max_wait_s: float = 0,
    *,
    max_util_pct: int = 90,
    reserve_mb: int = 512,
    reclaimable_mb: int = 0,
    poll_s: float = 15,
    task_name: str = "cuda-job",
    allow_cpu: bool = False,
) -> tuple[str, dict]:
    """Wait for a safe CUDA window, then hold a global exclusive lease.

    ``reclaimable_mb`` credits memory already occupied by the exact model that
    the caller will reuse. Utilization must still satisfy ``max_util_pct``, so
    a busy resident model is never treated as available capacity.
    """
    required_free_mb = max(int(required_mb), int(min_mb)) + int(reserve_mb)
    max_wait_s = float(os.environ.get("SCI_GPU_WAIT_S", max_wait_s))
    poll_s = max(1.0, float(os.environ.get("SCI_GPU_POLL_S", poll_s)))
    max_util_pct = int(os.environ.get("SCI_GPU_MAX_UTIL_PCT", max_util_pct))
    start = time.monotonic()
    last_report = -60.0

    while True:
        elapsed = time.monotonic() - start
        acquired, owner = _try_acquire_lock(task_name)
        snapshots: list[dict[str, int | str]] = []
        if acquired:
            try:
                snapshots = probe_gpus()
            except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
                gpu_unlock()
                if allow_cpu:
                    return "cpu", {"device": "cpu", "reason": str(exc)}
                raise RuntimeError(f"CUDA probe failed: {exc}") from exc

            candidates = []
            for snapshot in snapshots:
                effective_free = int(snapshot["free_mb"]) + int(reclaimable_mb)
                if effective_free >= required_free_mb and int(snapshot["util_pct"]) <= max_util_pct:
                    candidates.append((effective_free, -int(snapshot["util_pct"]), snapshot))
            if candidates:
                snapshot = max(candidates, key=lambda item: (item[0], item[1]))[2]
                index = int(snapshot["index"])
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.set_device(index)
                except ImportError:
                    pass
                metadata = {
                    "device": f"cuda:{index}",
                    "task": task_name,
                    "waited_s": round(elapsed, 1),
                    "required_free_mb": required_free_mb,
                    "reclaimable_mb": int(reclaimable_mb),
                    "max_util_pct": max_util_pct,
                    "snapshot": snapshot,
                    "lock_path": str(LOCK_PATH),
                }
                print(
                    "[GPU-SCHED] acquired "
                    f"cuda:{index} for {task_name}; free={snapshot['free_mb']} MB, "
                    f"util={snapshot['util_pct']}%, waited={elapsed:.1f}s",
                    flush=True,
                )
                return f"cuda:{index}", metadata
            gpu_unlock()

        if max_wait_s <= 0 or elapsed >= max_wait_s:
            status = snapshots if snapshots else {"lock_owner": owner}
            if allow_cpu:
                return "cpu", {"device": "cpu", "waited_s": round(elapsed, 1), "status": status}
            raise TimeoutError(
                f"No safe CUDA window for {task_name} after {elapsed:.1f}s; "
                f"need {required_free_mb} MB effective free and util <= {max_util_pct}%; "
                f"status={status}"
            )

        if elapsed - last_report >= 60:
            if acquired and snapshots:
                state = "; ".join(
                    f"gpu{row['index']} free={row['free_mb']}MB util={row['util_pct']}%"
                    for row in snapshots
                )
            else:
                state = f"lease held by {owner or 'another process'}"
            print(
                f"[GPU-SCHED] waiting for {task_name}: {state}; elapsed={elapsed:.0f}s",
                flush=True,
            )
            last_report = elapsed
        time.sleep(min(poll_s, max(1.0, max_wait_s - elapsed)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect current CUDA scheduler inputs.")
    parser.add_argument("--probe", action="store_true", help="Print live NVIDIA GPU state as JSON.")
    args = parser.parse_args()
    if args.probe:
        print(json.dumps(probe_gpus(), indent=2))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
