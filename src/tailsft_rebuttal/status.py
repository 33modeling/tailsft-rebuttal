"""status: 움직이는 숫자(저장된 행)와 작업별 시작 횟수, 재시작만 반복하는 작업 경고, 요약 상자는 맨 아래(KST). ASCII 만.
막는 사고: V9-004(재시작 30번 넘는 작업을 RUNNING 으로, 모니터가 21시간 '정상'), SDRL-001, STATUS-028, V8-087/099/103,
7f82ee5-c, 88bb0c6(클러스터 터미널 한국어 깨짐). POLICY R6."""
from __future__ import annotations

import datetime as dt
import importlib.util
import time
from pathlib import Path

from . import tasks as T
from .resume import read_json

KST = dt.timezone(dt.timedelta(hours=9))


def kst(ts=None):
    return dt.datetime.fromtimestamp(ts or time.time(), KST).strftime("%m-%d %H:%M KST")


def rows(runs, cfg, leases):
    by_id = {t["id"]: t for t in cfg["tasks"]}
    out = []
    for t in cfg["tasks"]:
        folder = T.task_dir(runs, t)
        prog = read_json(folder / "progress.json", {}) or {}
        lease = leases.root / t["id"].replace("/", "~")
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
        starts = prog.get("starts", 0)
        hist = prog.get("done_at_starts", [])
        stuck = state != "DONE" and starts >= 3 and len(hist) >= 3 and len(set(hist[-3:])) == 1
        out.append({"id": t["id"], "state": state, "done": prog.get("done", 0), "total": prog.get("total", t.get("rows", 0)),
                    "starts": starts, "stuck": stuck, "failures": leases.failure_count(t["id"]),
                    "code": prog.get("code", "-")})
    return out


def render(runs, cfg, leases, full=False):
    rs = rows(runs, cfg, leases)
    lines = [f"tailsft-rebuttal status  {kst()}  code {leases.code}", "saved/total: sft = optimizer steps, grpo = steps (latest checkpoint), eval = rows (problem x seed set), init-ce = examples"]
    attention = [f"  ! {r['id']}: FAILED {r['failures']}x under this code (the next run.sh start tries it again, at most 2 times per code version)" for r in rs if r["state"] == "FAILED"]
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
        for t in cfg["tasks"]:
            rec = read_json(leases._fail_path(t["id"]), {}) or {}
            for f in rec.get("failures", [])[-3:]:
                lines.append(f"  failure {t['id']} code {f.get('code')} {f.get('worker')}: "
                             + (f"NODE FAULT, not the task's: {str(f['node_fault'])[:200]}" if f.get("node_fault") else str(f.get("error"))[:200]))
    count = lambda s: sum(r["state"] == s for r in rs)
    left = sum(r["state"] != "DONE" for r in rs)
    saved = sum(r["done"] for r in rs)
    total = sum(r["total"] for r in rs)
    lines += ["+" + "-" * 62 + "+",
              f"| LEFT {left}  RUNNING {count('RUNNING')}  DONE {count('DONE')}  FAILED {count('FAILED')}  WAITING {count('WAITING') + count('CAN START')}".ljust(63) + "|",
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
