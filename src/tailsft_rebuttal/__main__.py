"""python -m tailsft_rebuttal --work <WORK> worker [--wait] | status [--full] | report --out <file> | restart-failed (run.sh calls it)
node-worker (used by run.sh): prints "<pid> <log file>" of the worker running on this node, exit 1 when there is none.
end-orphans (used by run.sh before the GPU check): ends GPU processes that a killed worker left on this node."""
from __future__ import annotations

import argparse
import os
import signal
import sys
import threading
import time
import traceback
from pathlib import Path

from . import children, gpu_check
from . import lease as L
from . import node_lock
from . import operations
from . import resume
from . import storage
from . import status as S
from . import tasks as T
from .gate import GateStop
from .lease import LeaseLost, Leases
from .resume import Interrupted

PREFIX = "TAILSFT_REBUTTAL"
REPO = Path(__file__).resolve().parents[2]
INCOMPLETE = 4


def main(argv=None):
    ap = argparse.ArgumentParser(prog="tailsft_rebuttal", description=__doc__)
    ap.add_argument("--work", default=os.environ.get(f"{PREFIX}_WORK"), required=os.environ.get(f"{PREFIX}_WORK") is None)
    ap.add_argument("--config", default=str(REPO / "configs" / "experiment.json"))
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("worker"); w.add_argument("--wait", action="store_true")
    w.add_argument("--limit", type=int, help="smoke run: N rows per task into runs-smoke/ (never counted as results)")
    s = sub.add_parser("status"); s.add_argument("--full", action="store_true")
    s.add_argument("--require-complete", action="store_true", help=argparse.SUPPRESS)
    r = sub.add_parser("report"); r.add_argument("--out", required=True)
    sub.add_parser("restart-failed")
    sub.add_parser("node-worker")
    sub.add_parser("end-orphans")
    a = ap.parse_args(argv)
    if a.cmd == "node-worker":
        found = node_lock.holder()
        if found:
            print(found["pid"], found["log"])
        return 0 if found else 1
    runs = Path(a.work) / "runs"
    if a.cmd == "end-orphans":
        if node_lock.take():     # held: a live worker owns them
            children.end_orphans(runs / ".leases")
        return 0
    cfg = T.load_config(a.config)
    if (runs / "SMOKE.json").exists():
        sys.exit(f"{runs} holds smoke output (SMOKE.json); smoke runs go to runs-smoke/ and are never results")
    if a.cmd == "worker" and a.limit:
        runs = Path(a.work) / "runs-smoke"   # smoke 결과는 따로, 표시도 따로(집계에 섞인 사고)
        runs.mkdir(parents=True, exist_ok=True)
        (runs / "SMOKE.json").write_text('{"smoke": true, "limit": %d}' % a.limit)
        real = sorted({t["kind"] for t in cfg["tasks"] if t["kind"] in T.REAL_KINDS})
        if real:   # 실제 작업은 줄 수를 줄여 돌릴 수 없다(smoke 값이 결과로 섞인 사고 TAG-c9cf60b)
            sys.exit(f"--limit is for the template example tasks only; this config has {real}")
        cfg = {**cfg, "tasks": [{**t, "rows": min(t["rows"], a.limit)} for t in cfg["tasks"]]}
    leases = Leases(runs, code=os.environ.get(f"{PREFIX}_CODE", "unknown"),
                    stale=float(os.environ.get(f"{PREFIX}_STALE", "900")), read_only=a.cmd == "status")
    if a.cmd == "status":
        S.write_progress(runs, cfg, leases)
        print(operations.ops.summary(runs.parent))
        print(S.render(runs, cfg, leases, full=a.full))
        if a.require_complete:
            return completion_status(runs, cfg)
    elif a.cmd == "report":
        out = Path(a.out)
        if out.suffix != ".txt":   # R17: the cluster writes text only; .tex tables are made on the PC from this file
            print(f"report writes plain text only (.txt), not {out.name}", file=sys.stderr)
            return 2
        out.parent.mkdir(parents=True, exist_ok=True)
        if any(t["kind"] in T.REAL_KINDS for t in cfg["tasks"]):
            from .analysis import report
            text = report(Path(a.work), runs, cfg, S.render(runs, cfg, leases, full=True))
        else:
            lines = [S.render(runs, cfg, leases, full=True), ""]
            for t in cfg["tasks"]:
                final = T.read_lines(T.task_dir(runs, t) / "results.jsonl")
                ok = sum(1 for x in final if x.get("ok"))
                lines.append(f"{t['id']}: {len(final)} rows" + (f", passed {ok}" if "min_ok" in t else ""))
            text = "\n".join(lines) + "\n"
        S.write_progress(runs, cfg, leases)
        out.write_text(text.rstrip("\n") + "\n" + operations.ops.summary(runs.parent)
                       + "\n\n== progress\n" + S.progress_lines(runs))
        print(out)
    elif a.cmd == "restart-failed":
        n = storage.patient(leases.restart_failed, "reopening STOPPED tasks")
        print(f"STOPPED tasks: {n['reopened']} tried again, {n['kept']} stay STOPPED until the code changes")
    else:
        if not node_lock.take():     # 이 노드의 GPU 는 이미 다른 worker 가 쓴다: 겹쳐 돌면 서로 메모리 부족으로 죽는다
            print(f"a worker already runs on this node: {node_lock.holder()}", flush=True)
            return node_lock.BUSY
        if not os.environ.get(children.NODE_GPUS):   # run.sh gives the list it tested
            os.environ[children.NODE_GPUS] = ",".join(children.gpu_ids())
        return worker(runs, cfg, leases, a.wait)
    return 0


BROKEN_AFTER = 3   # 서로 다른 작업이 이만큼 연달아 실패하고 그 사이 끝난 작업이 없으면 이 노드의 고장으로 본다


def completion_status(runs, cfg):
    missing = sum(not T.is_done(runs, t) for t in cfg["tasks"])
    if missing:
        print(f"INCOMPLETE: {missing}/{len(cfg['tasks'])} tasks unfinished, including stopped or blocked tasks. "
              "See status above and runs/.failures/.", file=sys.stderr)
        return INCOMPLETE
    return 0


class Stopped(BaseException):
    """A stop signal during the GPU check; not an Exception, which gpu_check.node_fault takes for a failed check."""


def node_fault(error):
    """Why the failure of a task (its processes have ended) is the fault of this node, else None. All GPUs are tested,
    alone, under load and together (idle: this process keeps no model on them). A stop during the test ends the test
    processes too (Interrupted)."""
    old = {}

    def stop(signum, frame):
        for s in old:
            signal.signal(s, signal.SIG_IGN)
        raise Stopped(signal.Signals(signum).name)
    if threading.current_thread() is threading.main_thread():
        for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGUSR1):
            old[s] = signal.getsignal(s)
        for s in old:
            signal.signal(s, stop)
    try:
        left = children.stuck()
        if left:
            return f"processes {left} of the task did not end after SIGKILL and may hold the GPUs"
        return gpu_check.node_fault(error, children.gpu_ids(), group=True, idle=True)
    except Stopped as e:
        raise Interrupted(str(e)) from None
    except Exception as e:     # the test itself failed: only the error of the task can still name a GPU
        print(f"the GPU check itself failed: {type(e).__name__}: {e}", flush=True)
        return gpu_check.hardware_error(error)
    finally:
        for s, h in old.items():
            signal.signal(s, h)


def worker(runs, cfg, leases, wait):
    resume._asked.clear()
    leases.beat_worker()
    try:
        return _worker(runs, cfg, leases, wait)
    finally:
        leases.end_worker()


def _worker(runs, cfg, leases, wait):
    row = {}       # 마지막으로 끝낸 작업 뒤에 연달아 실패한 작업 id -> 종류
    tried = set()  # 이 worker 가 시작한 작업(--wait 없이는 한 번씩만)
    tries = 0      # 저장소 오류로 연달아 기다린 횟수
    while True:
        try:
            code = _round(runs, cfg, leases, wait, row, tried)
        except OSError as error:       # 가득 찼거나 끊긴 저장소: 작업의 실패도 worker 의 끝도 아니다
            if not storage.fault(error):
                raise
            if resume.stop_asked():
                return 130
            tries += 1
            storage.waiting(error, "the queue")
            time.sleep(storage.pause_seconds(tries))
            continue
        storage.ok()
        tries = 0
        if code in (AGAIN, IDLE) and resume.stop_asked():
            print(f"stopped ({resume.stop_asked()})", flush=True)
            return 130
        if code == IDLE:
            time.sleep(storage.pause_seconds())
        elif code != AGAIN:
            return code


AGAIN, IDLE = "again", "idle"


def _record(leases, t, error, node_fault=None):
    storage.patient(lambda: leases.record_failure(t["id"], error, node_fault=node_fault), "recording a failure")


def _round(runs, cfg, leases, wait, row, tried):
    """작업 하나를 잡아 끝까지 돈다. AGAIN(목록을 처음부터 다시 본다: 그 사이 풀린 앞 작업이 먼저다), IDLE(지금 할 것이 없음)
    또는 worker 의 종료 코드."""
    by_id = {t["id"]: t for t in cfg["tasks"]}
    # 방금 실패한 종류는 뒤로: 한 종류의 코드 오류 때문에 멀쩡한 노드가 멈추지 않게 다른 종류를 먼저 한다
    budget = operations.ops.remaining_seconds()
    for t in operations.ordered(runs, cfg["tasks"], row, leases, budget):
        if T.is_done(runs, t) or leases.stopped(t["id"]) or T.blocked(runs, t, by_id):
            continue
        if leases.left_to_others(t["id"]) or (not wait and t["id"] in tried):
            continue
        if operations.ops.remaining_seconds() == 0:
            print("deadline exceeded, leaving pending work to the next worker", flush=True)
            return 130
        lease = leases.acquire(t["id"])
        if lease is None:
            continue
        tried.add(t["id"])
        return _run(runs, t, leases, lease, row)

    def dead(t):  # 끝날 수 없는 작업: 멈췄거나, 기다리는 작업이 멈춤
        return leases.stopped(t["id"]) or any(dead(by_id[x]) for x in t.get("after", []))
    if not wait:
        return 0
    if all(T.is_done(runs, t) or dead(t) for t in cfg["tasks"]):
        return completion_status(runs, cfg)
    return IDLE


def _run(runs, t, leases, lease, row):
    L.set_current(lease)
    try:
        print(f"{time.strftime('%H:%M:%S')} {leases.worker} start {t['id']}", flush=True)
        with operations.track(runs, t, leases.code):
            T.run(runs, t, leases.code)
        print(f"{time.strftime('%H:%M:%S')} done {t['id']}", flush=True)
        row.clear()
    except LeaseLost as e:            # 새 주인이 이어서 한다: 실패도 완료도 적지 않는다
        print(f"lost {t['id']} ({e}); stopped here without saving", flush=True)
    except Interrupted as e:          # 멈춤: 실패로 세지 않고 lease 만 놓는다
        print(f"interrupted {t['id']} ({e}); saved, released", flush=True)
        return 130
    except GateStop as e:
        if lease.lost():
            return AGAIN
        _record(leases, t, f"GateStop: {e}")
        print(f"STOP {t['id']}: {e}", flush=True)
    except Exception as e:
        fault = storage.fault(e)
        if fault:                     # 작업의 잘못이 아니다: lease 를 놓고 기다렸다가 마지막 저장에서 다시
            print(f"storage error during {t['id']}; released, not counted: {str(e)[-1000:]}", flush=True)
            raise fault
        if lease.lost():              # 빼앗긴 뒤의 오류는 이 작업의 실패가 아니다
            print(f"lost {t['id']}; stopped here", flush=True)
            return AGAIN
        error = traceback.format_exc()
        traceback.print_exc()
        try:
            broken = node_fault(error)   # the task's fault, or this node's?
        except Interrupted as e:
            print(f"interrupted {t['id']} ({e}) after a failure; released", flush=True)
            return 130
        if not lease.lost():
            _record(leases, t, error, broken)
        if broken:
            print(f"NODE STOPPED {leases.worker}: {broken}. Not counted against {t['id']}; it goes on from its "
                  "last save on another node", flush=True)
            return gpu_check.NODE_FAULT_EXIT
        row[t["id"]] = t["kind"]
    finally:
        L.set_current(None)
        lease.release()
    if len(row) >= BROKEN_AFTER:
        print(f"NODE STOPPED {leases.worker}: {len(row)} different tasks failed in a row and none finished in "
              f"between ({', '.join(row)}); see runs/.failures/", flush=True)
        return 1
    return AGAIN


if __name__ == "__main__":
    sys.exit(main())
