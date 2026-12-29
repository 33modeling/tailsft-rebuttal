"""status: 움직이는 숫자(저장된 행)와 작업별 시작 횟수, 재시작만 반복하는 작업 경고, 요약 상자는 맨 아래(KST). ASCII 만.
막는 사고: V9-004(재시작 30번 넘는 작업을 RUNNING 으로, 모니터가 21시간 '정상'), SDRL-001, STATUS-028, V8-087/099/103,
7f82ee5-c, 88bb0c6(클러스터 터미널 한국어 깨짐). POLICY R6."""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import math
import time
from pathlib import Path

from . import data
from . import tasks as T
from .lease import CAUSE

KST = dt.timezone(dt.timedelta(hours=9))


def kst(ts=None):
    return dt.datetime.fromtimestamp(ts or time.time(), KST).strftime("%m-%d %H:%M KST")


def read_record(path, problems):
    """One dict. What cannot be read or has another shape gives {} and is named in problems: the screen neither ends nor shows
    a silent 0."""
    try:
        value = json.loads(path.read_text())
    except (FileNotFoundError, NotADirectoryError):
        return {}
    except (OSError, ValueError, RecursionError) as error:
        problems.append(f"{path}: cannot be read ({type(error).__name__})")
        return {}
    if not isinstance(value, dict):
        problems.append(f"{path}: not a record ({type(value).__name__})")
        return {}
    return value


def number(record, key, default, path, problems):
    value = record.get(key, default)
    if type(value) in (int, float) and math.isfinite(value):
        return value
    problems.append(f"{path}: {key} is not a number")
    return default


def reason(failure):
    """The first real error of a failure and the last line of its text; a record of older code has only the text. ASCII."""
    lines = [x.strip() for x in str(failure.get("error", "")).splitlines() if any(c.isalnum() for c in x)] or ["?"]
    last = lines[-1].split(CAUSE)[-1]
    if last != lines[-1] and len(lines) > 1:      # the cause was added below the log tail
        last = lines[-2]
    first = str(failure.get("first") or last)
    return (first[:200] + (f" | last: {last[:200]}" if last[:200] != first[:200] else "")).encode("ascii", "replace").decode()


def unplanned(cfg, leases, problems):
    """Live leases on tasks this checkout does not list (another code version renamed them): their nodes are not idle."""
    planned, out = {t["id"].replace("/", "~") for t in cfg["tasks"]}, []
    try:
        found = sorted(p for p in leases.root.iterdir() if not p.name.startswith(".") and p.name not in planned)
    except OSError:
        return out
    for path in found:
        try:
            age = leases._age(path)
            if age is not None and age <= leases.stale and not leases._dead_local(path):
                owner = read_record(path / "owner.json", problems)
                out.append(f"{path.name.replace('~', '/')} on {owner.get('worker', '?')} code {owner.get('code', '?')}")
        except OSError as error:
            problems.append(f"{path}: cannot be read ({type(error).__name__})")
    return out


def rows(runs, cfg, leases, problems=None):
    problems = [] if problems is None else problems
    by_id = {t["id"]: t for t in cfg["tasks"]}
    out = []
    for t in cfg["tasks"]:
        folder = T.task_dir(runs, t)
        path = folder / "progress.json"
        prog = read_record(path, problems)
        fails = read_record(leases._fail_path(t["id"]), problems).get("failures", [])
        lease = leases.root / t["id"].replace("/", "~")
        failures, differs = 0, ""
        try:
            failures = leases.failure_count(t["id"])
            age = leases._age(lease) if lease.exists() else None
            if T.is_done(runs, t):
                state = "DONE"
            elif leases.stopped(t["id"]):
                state = "FAILED"
            elif age is not None and age <= leases.stale and not leases._dead_local(lease):
                state = "RUNNING"
            elif T.blocked(runs, t, by_id):
                state = "WAITING"
            else:
                state = "CAN START"
            if state != "DONE":
                differs = T.changed(runs, t)
        except OSError as error:
            problems.append(f"{error.filename or folder}: cannot be read ({type(error).__name__})")
            state = "UNREADABLE"
        starts = int(number(prog, "starts", 0, path, problems))
        hist = prog.get("done_at_starts", [])
        hist = [str(x) for x in hist] if isinstance(hist, list) else []
        stuck = state != "DONE" and starts >= 3 and len(hist) >= 3 and len(set(hist[-3:])) == 1
        out.append({"id": t["id"], "state": state, "done": int(number(prog, "done", 0, path, problems)),
                    "total": int(number(prog, "total", t.get("rows", 0), path, problems)),
                    "starts": starts, "stuck": stuck, "failures": failures, "changed": differs,
                    "tries": [f for f in fails if isinstance(f, dict)] if isinstance(fails, list) else [],
                    "code": prog.get("code", "-")})
    return out


def render(runs, cfg, leases, full=False):
    problems = []
    rs = rows(runs, cfg, leases, problems)
    extra = unplanned(cfg, leases, problems)
    lines = [f"tailsft-rebuttal status  {kst()}  code {leases.code}", "saved/total: sft = optimizer steps, grpo = steps (latest checkpoint), eval = rows (problem x seed set), init-ce = examples"]
    attention = [f"  ! {r['id']}: FAILED {r['failures']}x under this code (the next run.sh start tries it again, at most 2 times per code version)"
                 + (f"\n      {reason(r['tries'][-1])}" if r["tries"] else "") for r in rs if r["state"] == "FAILED"]
    attention += [f"  ! {r['id']}: finished under other settings ({r['changed']}); that result is kept and NOT counted" for r in rs if r["changed"]]
    attention += [f"  ! running, but not in this checkout's task list (other code version): {x}" for x in extra]
    try:
        if data.prompts_changed(Path(runs).parent):
            attention.append("  ! the prompt format differs from the one $WORK/data was built with: finished results are of the old format, and "
                             "new evaluations refuse to run; use that code version or a new WORK")
    except (OSError, AttributeError) as error:
        problems.append(f"data/DONE.json: cannot be read ({type(error).__name__})")
    attention += [f"  ! {x}" for x in dict.fromkeys(problems)]
    attention += [f"  ! {r['id']}: {r['starts']} starts and no new rows since the last 3 (restarting without progress)" for r in rs if r["stuck"]]
    attention += [f"  ! {r['id']}: last progress from code {r['code']}, now {leases.code}" for r in rs if r["code"] not in ("-", leases.code) and r["state"] != "DONE"]
    lines += ["needs attention:"] + (attention or ["  none"])
    shown = rs if full else [r for r in rs if r["state"] in ("RUNNING", "FAILED", "CAN START") or r["stuck"]][:20]
    lines.append(f"{'task':<44} {'state':<10} {'saved/total':>15} {'starts':>6}")
    for r in shown:
        lines.append(f"{r['id'][:44]:<44} {r['state']:<10} {r['done']:>7}/{r['total']:<7} {r['starts']:>6}")
    if not full and len(shown) < len(rs):
        lines.append(f"  ({len(rs) - len(shown)} more tasks; run.sh status --full lists all)")
    if full:
        for r in rs:
            for f in r["tries"][-3:]:
                lines.append(f"  failure {r['id']} code {f.get('code')} {f.get('worker')}: "
                             + (f"NODE FAULT, not the task's: {str(f['node_fault'])[:200]}" if f.get("node_fault") else reason(f)))
    count = lambda s: sum(r["state"] == s for r in rs)
    left = sum(r["state"] != "DONE" for r in rs)
    saved = sum(r["done"] for r in rs)
    total = sum(r["total"] for r in rs)
    lines += ["+" + "-" * 62 + "+",
              f"| LEFT {left}  RUNNING {count('RUNNING') + len(extra)}  DONE {count('DONE')}  FAILED {count('FAILED')}  WAITING {count('WAITING') + count('CAN START')}".ljust(63) + "|",
              f"| tasks done {count('DONE')}/{len(rs)}   at {kst()}".ljust(63) + "|",
              "+" + "-" * 62 + "+"]
    return "\n".join(lines)


def write_progress(runs, cfg, leases):
    """Counts of this moment into runs/progress/ (LIVE.md for the agent, lines.txt for the report file). An aid only:
    no error here reaches the screen or the queue."""
    try:
        if not runs.is_dir():
            return False
        path = Path(__file__).resolve().parents[2] / "scripts" / "progress.py"
        spec = importlib.util.spec_from_file_location("tailsft_progress", path)
        progress = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(progress)
        rs = rows(runs, cfg, leases)
        from .operations import publish
        publish(runs, rs, cfg)
        attention = [f"{r['id']}: FAILED {r['failures']}x under this code" for r in rs if r["state"] == "FAILED"]
        attention += [f"{r['id']}: {r['starts']} starts without new rows" for r in rs if r["stuck"]]
        return progress.record_live(runs / "progress", code=leases.code, attention=attention, now=time.time(),
                                    stages=progress.adapter().rows(cfg["tasks"], {r["id"]: r["state"] for r in rs}))
    except Exception:  # noqa: BLE001
        return False


def progress_lines(runs):
    try:
        return (runs / "progress" / "lines.txt").read_text(encoding="utf-8")
    except OSError:
        return "(no progress record)\n"
