"""Queue scheduling and observations. Lease and result files remain authoritative."""
from __future__ import annotations

import contextlib
from contextvars import ContextVar
import math
from pathlib import Path
import statistics

from . import checkpoints, children, h100_ops as ops, h100_recovery as rec, lease, reliability
from .resume import Interrupted, read_json, read_lines, write_json

PROJECT = "tailsft-rebuttal"
_active = ContextVar("active_run", default=None)
_recent = ContextVar("recent_model", default=())


def _profile(runs, task):
    # Compare whole, fresh attempts only. A seed or model name is not an amount of work.
    config = {k: task[k] for k in ("kind", "bench", "temperature", "rows", "grpo") if k in task}
    if "sft" in task:
        config["sft"] = {k: v for k, v in task["sft"].items() if k not in ("seed", "lr")}
    return Path(runs).parent / ".h100-ops" / "duration" / checkpoints.fingerprint(config)


def _record_duration(runs, task, row):
    elapsed = row.get("elapsed")
    if not row.get("gpus") or row.get("restarts") or row.get("prior_unclosed") or not elapsed or elapsed < 1:
        return
    try:
        path = _profile(runs, task) / (checkpoints.fingerprint(task["id"]) + ".json")
        write_json(path, {"seconds": elapsed, "gpus": row["gpus"]}, guard=lease.check)
    except OSError:
        pass


def estimate(runs, task, cache=None):
    """Seconds to finish the current stage at the throughput observed since its most recent start."""
    row = read_json(Path(runs) / task["id"] / "progress.json", {})
    if not isinstance(row, dict):
        return None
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
    if row.get("done"):
        return None
    profile = _profile(runs, task)
    if cache is not None and profile in cache:
        return cache[profile]
    try:
        times = [read_json(p, {}).get("seconds") for p in profile.glob("*.json")]
        observed = [t for t in times if type(t) in (float, int) and t > 0 and math.isfinite(t)]
        seconds = statistics.median(observed) if observed else None
    except (AttributeError, OSError):
        return None
    if cache is not None:
        cache[profile] = seconds
    return seconds


def ordered(runs, tasks, failures, leases, left):
    profiles = {}
    def key(t):
        fit, cold, eta = rec.rank(Path(runs).parent, t["id"], estimate(runs, t, profiles), left,
                                  model=reliability.model_key(t), loaded=_recent.get())
        # A different node's failure may be retried here. left_to_others still vetoes a local replay.
        return (t["kind"] in failures.values(), t["id"] in failures, fit,
                not leases.failure_count(t["id"]), cold, eta)
    return sorted(tasks, key=key)


@contextlib.contextmanager
def track(runs, task, code):
    if Path(runs).name == "runs-smoke":
        yield
        return
    gpu = task["kind"] in ("sft", "grpo", "eval", "init_ce")
    run = ops.Run(Path(runs).parent, PROJECT, task["id"], gpus=len(children.gpu_ids()) if gpu else 0,
                  config=task, code=code, estimated_seconds=estimate(runs, task))
    folder = Path(runs) / task["id"]
    costs = folder / "checkpoint-cost.jsonl"
    token = _active.set((run, task["kind"], folder))
    def account():
        try:
            for event in read_lines(costs)[first:]:
                if isinstance(event, dict):
                    run.checkpoint_cost(event.get("seconds"), event.get("bytes"))
        except OSError:
            pass
    first = 0
    try:
        first = len(read_lines(costs))
        yield
    except BaseException as exc:
        state = ("lost" if isinstance(exc, lease.LeaseLost) else
                 "stopped" if isinstance(exc, (Interrupted, KeyboardInterrupt)) else "failed")
        account()
        run.finish(state, exc)
        raise
    else:
        # Workers are short lived. This is a filesystem cache affinity hint, not a resident GPU model.
        if reliability.model_key(task):
            _recent.set((reliability.model_key(task),))
        account()
        run.finish()
        _record_duration(runs, task, run.row)
    finally:
        _active.reset(token)


def observe(row, *, saved=True, stage=None):
    active = _active.get()
    if active is not None:
        run, kind, folder = active
        stage = stage or kind
        check = not saved and kind in ("sft", "grpo")
        if saved and run.row.get("saved_stage") == stage and run.row.get("saved_step") == row["done"]:
            saved = False
        run.progress(row["done"], row["total"], stage=stage, saved=saved)
        if check:
            reliability.check_progress(folder, run)


def publish(runs, rows, cfg=None):
    if Path(runs).name == "runs-smoke":
        return
    count = lambda state: sum(r["state"] == state for r in rows)
    issues = [r["id"] + ": no progress" for r in rows if r["stuck"]]
    issues += [r["id"] + ": invalid completion" for r in rows
               if r["state"] != "DONE" and (Path(runs) / r["id"] / "COMPLETE.json").exists()]
    if cfg:
        issues.extend(rec.audit(Path(runs).parent, PROJECT, reliability.records(runs, cfg, rows)))
    ops.publish(Path(runs).parent, PROJECT, len(rows), count("DONE"), failed=count("FAILED"),
                running=count("RUNNING"), issues=issues)
