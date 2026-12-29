"""Queue scheduling and observations. Lease and result files remain authoritative."""
from __future__ import annotations

import contextlib
from contextvars import ContextVar
import math
from pathlib import Path

from . import children, h100_ops as ops, lease
from .resume import Interrupted, read_json

PROJECT = "tailsft-rebuttal"
_active = ContextVar("active_run", default=None)


def estimate(runs, task):
    """Seconds to finish the current stage at the throughput observed since its most recent start."""
    row = read_json(Path(runs) / task["id"] / "progress.json", {})
    try:
        delta = row["done"] - row["done_at_starts"][-1]
        elapsed = row["updated"] - row["last_start"]
        remaining = row["total"] - row["done"]
        if delta > 0 and elapsed > 0 and remaining > 0:
            seconds = elapsed * remaining / delta
            if math.isfinite(seconds):
                return seconds
    except (KeyError, TypeError, IndexError, OverflowError):
        pass
    return None


def ordered(runs, tasks, failures, leases, left):
    def key(t):
        eta = estimate(runs, t) if left is not None else None
        fit = 1 if eta is None else (0 if eta <= left else 2)
        # A different node's failure may be retried here. left_to_others still vetoes a local replay.
        return (t["kind"] in failures.values(), t["id"] in failures, fit,
                not leases.failure_count(t["id"]), eta or 0)
    return sorted(tasks, key=key)


@contextlib.contextmanager
def track(runs, task, code):
    if Path(runs).name == "runs-smoke":
        yield
        return
    gpu = task["kind"] in ("sft", "grpo", "eval", "init_ce")
    run = ops.Run(Path(runs).parent, PROJECT, task["id"], gpus=len(children.gpu_ids()) if gpu else 0,
                  config=task, code=code, estimated_seconds=estimate(runs, task))
    token = _active.set((run, task["kind"]))
    try:
        yield
    except BaseException as exc:
        state = ("lost" if isinstance(exc, lease.LeaseLost) else
                 "stopped" if isinstance(exc, (Interrupted, KeyboardInterrupt)) else "failed")
        run.finish(state, exc)
        raise
    else:
        run.finish()
    finally:
        _active.reset(token)


def observe(row, *, saved=True, stage=None):
    active = _active.get()
    if active is not None:
        run, kind = active
        stage = stage or kind
        if saved and run.row.get("saved_stage") == stage and run.row.get("saved_step") == row["done"]:
            saved = False
        run.progress(row["done"], row["total"], stage=stage, saved=saved)


def publish(runs, rows):
    if Path(runs).name == "runs-smoke":
        return
    count = lambda state: sum(r["state"] == state for r in rows)
    issues = [r["id"] + ": no progress" for r in rows if r["stuck"]]
    issues += [r["id"] + ": invalid completion" for r in rows
               if r["state"] != "DONE" and (Path(runs) / r["id"] / "COMPLETE.json").exists()]
    ops.publish(Path(runs).parent, PROJECT, len(rows), count("DONE"), failed=count("FAILED"),
                running=count("RUNNING"), issues=issues)
