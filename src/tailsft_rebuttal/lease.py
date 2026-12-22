"""여러 노드·GPU worker 가 $WORK/runs 하나를 나눠 쓰는 lease 와 실패 기록 (패턴 출처: sft-diffusion-rl src/sdrl/lease.py).

막는 사고: V8-035·V8-036·V8-039·V8-045(잠금·배정), fb48565(같은 hostname), a9ce5db(시작마다 실패 기록 삭제 → 6일간 완료 0),
OOM-046(같은 실패 무한 반복), V8-106/110/152(영구 제외). POLICY R4·R5.
- lease = runs/.leases/<task>/ 를 mkdir(네트워크 FS 에서도 원자적), owner.json(host·gpu·pid)을 beat 초마다 다시 씀.
  stale 초 넘게 오래됐거나 이 호스트에서 주인 프로세스가 없으면 다른 worker 가 가져간다(작업은 마지막 저장에서 재개).
- 실패 = runs/.failures/<task>.json, (작업, 코드 버전) 단위로 센다. 같은 코드로 max_failures 번이면 STOPPED,
  새 코드면 새 예산. 시작할 때 기록을 통째로 지우지 않는다. 멈춤 신호(Interrupted)는 실패로 세지 않는다.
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
