"""여러 노드·GPU worker 가 $WORK/runs 하나를 나눠 쓰는 lease 와 실패 기록 (패턴 출처: sft-diffusion-rl src/sdrl/lease.py).

막는 사고: V8-035·V8-036·V8-039·V8-045(잠금·배정), fb48565(같은 hostname), a9ce5db(시작마다 실패 기록 삭제 → 6일간 완료 0),
OOM-046(같은 실패 무한 반복), V8-106/110/152(영구 제외). POLICY R4·R5.
- lease = runs/.leases/<task>/ 를 mkdir(네트워크 FS 에서도 원자적), owner.json(host·gpu·pid)을 beat 초마다 다시 씀.
  stale 초 넘게 오래됐거나 이 호스트에서 주인 프로세스가 없으면 다른 worker 가 가져간다(작업은 마지막 저장에서 재개).
- 실패 = runs/.failures/<task>.json, (작업, 코드 버전) 단위로 센다. 같은 코드로 max_failures 번이면 STOPPED,
  새 코드면 새 예산. 한 노드에서 실패한 작업의 다음 시도는 살아 있는 다른 노드가 맡는다(left_to_others). 시작할 때 기록을 통째로 지우지 않는다. 멈춤 신호(Interrupted)는 실패로 세지 않는다.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import threading
import time
from pathlib import Path

from .resume import read_json, write_json


def worker_name():
    return f"{socket.gethostname()}:gpu{os.environ.get('CUDA_VISIBLE_DEVICES', 'cpu')}:pid{os.getpid()}"


class Leases:
    def __init__(self, runs, *, code="unknown", worker=None, beat=60., stale=900., max_failures=2):
        self.root, self.failures = Path(runs) / ".leases", Path(runs) / ".failures"
        self.root.mkdir(parents=True, exist_ok=True)
        self.failures.mkdir(parents=True, exist_ok=True)
        self.code, self.worker = code, worker or worker_name()
        self.beat, self.stale, self.max_failures = beat, stale, max_failures

    def _age(self, path):
        try:
            return time.time() - (path / "owner.json").stat().st_mtime
        except OSError:
            try:
                return time.time() - path.stat().st_mtime
            except OSError:
                return None

    def _dead_local(self, path):
        owner = read_json(path / "owner.json", {}) or {}
        parts = str(owner.get("worker", "")).split(":")
        if len(parts) < 3 or parts[0] != socket.gethostname() or not parts[-1].startswith("pid"):
            return False
        pid = parts[-1][3:]
        return pid.isdigit() and int(pid) != os.getpid() and not os.path.exists(f"/proc/{pid}")

    def acquire(self, task_id):
        path = self.root / task_id.replace("/", "~")
        if path.exists():
            age = self._age(path)
            if (age is None or age <= self.stale) and not self._dead_local(path):
                return None
            guard = self.root / f".takeover-{path.name}"
            try:
                guard.mkdir()
            except FileExistsError:
                return None
            try:
                shutil.rmtree(path, ignore_errors=True)
                path.mkdir()
            finally:
                guard.rmdir()
            return Lease(self, path)
        try:
            path.mkdir()
        except FileExistsError:
            return None
        return Lease(self, path)

    # ---------- 실패 ----------
    def _fail_path(self, task_id):
        return self.failures / (task_id.replace("/", "~") + ".json")

    def failure_count(self, task_id):
        rec = read_json(self._fail_path(task_id), {}) or {}
        return sum(1 for f in rec.get("failures", []) if f.get("code") == self.code)

    # ---------- 고장 난 노드 ----------
    def beat_worker(self):
        """runs/.workers/<worker>.json 을 beat 초마다 다시 쓴다: 다른 노드가 살아 있는지 알기 위한 것."""
        self._wstop = threading.Event()

        def loop():
            while True:
                try:
                    write_json(self._worker_file(), {"worker": self.worker, "at": time.time()})
                except OSError:
                    pass
                if self._wstop.wait(self.beat):
                    return
        self._wthread = threading.Thread(target=loop, daemon=True)
        self._wthread.start()

    def end_worker(self):
        self._wstop.set()
        self._wthread.join(timeout=5)
        self._worker_file().unlink(missing_ok=True)

    def _worker_file(self):
        folder = self.root.parent / ".workers"
        folder.mkdir(exist_ok=True)
        return folder / (self.worker.replace("/", "_").replace(":", "_") + ".json")

    def others(self):
        """지금 살아 있는 다른 worker 이름."""
        out = []
        for f in (self.root.parent / ".workers").glob("*.json"):
            rec = read_json(f, {}) or {}
            if rec.get("worker") not in (None, self.worker) and time.time() - float(rec.get("at", 0)) <= 3 * self.beat:
                out.append(rec["worker"])
        return out

    def left_to_others(self, task_id):
        """마지막 실패가 이 노드였고 다른 노드가 살아 있으면(없으면 이 GPU 였고 이 노드의 다른 worker 가 살아 있으면)
        다음 시도를 넘긴다. 마지막 실패만 보므로 두 노드가 서로 미루지 않는다."""
        rec = read_json(self._fail_path(task_id), {}) or {}
        last = next((str(f.get("worker")) for f in reversed(rec.get("failures", [])) if f.get("code") == self.code), None)
        host, slot = (lambda w: w.split(":")[0]), (lambda w: w.split(":")[:2])
        if last is None or host(last) != host(self.worker):
            return False
        others = self.others()
        return any(host(w) != host(self.worker) for w in others) or (slot(last) == slot(self.worker) and bool(others))

    def stopped(self, task_id):
        return self.failure_count(task_id) >= self.max_failures

    def record_failure(self, task_id, error):
        p = self._fail_path(task_id)
        rec = read_json(p, {"failures": []}) or {"failures": []}
        rec["failures"].append({"code": self.code, "worker": self.worker, "at": time.time(), "error": str(error)[-2000:]})
        write_json(p, rec)

    def retry_failed(self):
        """사람이 원인을 고친 뒤: 실패 기록 전부 지움."""
        n = 0
        for f in self.failures.glob("*.json"):
            f.unlink()
            n += 1
        return n


class Lease:
    def __init__(self, leases, path):
        self.leases, self.path = leases, path
        self._stop = threading.Event()
        self._write()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _write(self):
        write_json(self.path / "owner.json", {"worker": self.leases.worker, "code": self.leases.code, "at": time.time()})

    def _loop(self):
        while not self._stop.wait(self.leases.beat):
            try:
                self._write()
            except OSError:
                pass

    def release(self):
        self._stop.set()
        shutil.rmtree(self.path, ignore_errors=True)
