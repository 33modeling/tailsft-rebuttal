"""여러 노드·GPU worker 가 $WORK/runs 하나를 나눠 쓰는 lease 와 실패 기록 (패턴 출처: sft-diffusion-rl src/sdrl/lease.py).

막는 사고: V8-035·V8-036·V8-039·V8-045(잠금·배정), fb48565(같은 hostname), a9ce5db(시작마다 실패 기록 삭제 → 6일간 완료 0),
OOM-046(같은 실패 무한 반복), V8-106/110/152(영구 제외). POLICY R4·R5.
- lease = runs/.leases/<task>/ 를 mkdir(네트워크 FS 에서도 원자적), owner.json(host·gpu·pid)을 beat 초마다 다시 씀.
  stale 초 넘게 오래됐거나 이 노드에서 주인 프로세스가 없으면 다른 worker 가 가져간다(작업은 마지막 저장에서 재개).
  "이 노드"는 hostname 이 아니라 부팅 id + pid 이름공간이다: hostname 이 같은 컨테이너 둘이 서로의 lease 를 빼앗지 않는다.
  나이는 이 노드의 시계가 아니라 파일 서버의 시계로 잰다(_now).
- 실패 = runs/.failures/<task>.json, (작업, 코드 버전) 단위로 센다. 같은 코드로 max_failures 번이면 STOPPED,
  새 코드면 새 예산. run.sh 를 다시 켜면 STOPPED 를 같은 코드에서 2번까지 다시 연다(restart_failed). 한 노드에서 실패한 작업의 다음 시도는 살아 있는 다른 노드가 맡는다(left_to_others). 시작할 때 기록을 통째로 지우지 않는다. 멈춤 신호(Interrupted)는 실패로 세지 않는다.
- 주인 확인: owner.json 의 token 이 내 것이 아니면 빼앗긴 것이다. 그때는 owner.json 을 다시 쓰거나 폴더를 지우지 않고, check() 가
  LeaseLost 를 낸다. 저장소 오류로 읽을 수 없으면 기다렸다 다시 읽고, 끝내 확인하지 못하면 내 것이 아니라고 본다. 작업은 저장·내보내기·COMPLETE.json 앞에서 check() 를 부르고, 자식 프로세스에는 LEASE_ENV 로 알려 준다.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import threading
import time
import uuid
from functools import lru_cache
from pathlib import Path

from . import storage
from .gpu_check import counted
from .resume import Interrupted, read_json, write_json

LEASE_ENV = "TAILSFT_REBUTTAL_LEASE"   # 자식 프로세스용: "<lease 폴더>|<token>"
_current = threading.local()           # 이 스레드가 지금 돌리는 작업의 lease


class LeaseLost(Interrupted):
    """다른 worker 가 이 작업을 가져갔다. 저장하지 않고 멈춘다(새 주인이 같은 파일을 쓴다). 실패로 세지 않는다."""


@lru_cache(maxsize=1)
def node_id():
    """이 노드(컨테이너): 부팅 id + pid 이름공간. 같은 값일 때만 pid 를 비교할 수 있다. 모르면 빈 문자열."""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip() + "/" + os.readlink("/proc/self/ns/pid")
    except OSError:
        return ""


def pid_start(pid):
    """프로세스가 시작된 때(부팅 뒤 tick). 없거나 이미 끝났으면(좀비) None."""
    try:
        fields = Path(f"/proc/{int(pid)}/stat").read_text(errors="replace").rsplit(")", 1)[1].split()
    except (OSError, ValueError, TypeError, IndexError):
        return None
    return None if fields[0] in "ZX" else int(fields[19])


def myself():
    return {"node": node_id(), "pid": os.getpid(), "start": pid_start(os.getpid())}


def gone(record):
    """이 기록을 쓴 프로세스가 이 노드에서 죽었는가. 다른 노드의 것이거나 옛 코드의 기록이면 알 수 없다(False)."""
    if not isinstance(record, dict) or not record.get("node") or record["node"] != node_id():
        return False
    return pid_start(record.get("pid")) != record.get("start")


def _read_owner(path, token):
    """(내 것인가, 읽지 못한 이유). 읽지 못했으면 (None, 예외)."""
    try:
        owner = json.loads((Path(path) / "owner.json").read_text())
        return (owner.get("token") == token, None) if isinstance(owner, dict) else (None, ValueError("not an owner record"))
    except (FileNotFoundError, NotADirectoryError):
        return False, None
    except (OSError, ValueError) as error:
        return None, error


def owns(path, token):
    """owner.json 의 token 이 내 것인가. 폴더가 없으면 False, 지금 읽을 수 없으면 None(모름)."""
    return _read_owner(path, token)[0]


DAMAGED_WAIT = 10.0      # 읽히지만 owner 기록이 아닐 때 다시 보는 시간
STORAGE_WAIT = 900.0     # 저장소 오류를 기다리는 시간. 이만큼 새로 고치지 못한 lease 는 다른 worker 가 가져갔을 수 있다


def confirmed(path, token):
    """이 lease 가 지금 내 것임을 확인했는가. 읽을 수 없으면 기다렸다 다시 읽고, 끝내 모르면 False(쓸 권한이 없다)."""
    began = time.monotonic()
    while True:
        mine, error = _read_owner(path, token)
        if error is None:
            storage.ok()
            return mine
        broken = storage.fault(error)
        if broken:
            storage.waiting(error, "reading the owner of the task")
        left = began + (STORAGE_WAIT if broken else DAMAGED_WAIT) - time.monotonic()
        if left <= 0:
            return False
        time.sleep(min(1.0, left))


def set_current(lease):
    _current.lease = lease


def handle():
    """자식 프로세스 환경에 넣을 값(lease 없이 도는 시험이면 빈 dict)."""
    lease = getattr(_current, "lease", None)
    return {LEASE_ENV: f"{lease.path}|{lease.token}"} if lease else {}


def check():
    """이 작업의 lease 를 빼앗겼으면 LeaseLost. 공유 폴더에 쓰기 직전에 부른다. lease 없이 돌면 아무 일도 안 한다."""
    lease = getattr(_current, "lease", None)
    if lease:
        path, token = lease.path, lease.token
    elif os.environ.get(LEASE_ENV):
        path, token = os.environ[LEASE_ENV].rsplit("|", 1)
    else:
        return
    if not confirmed(path, token):
        raise LeaseLost(f"another worker took {Path(path).name.replace('~', '/')}, or its owner record stays unreadable")


def worker_name():
    return f"{socket.gethostname()}:gpu{os.environ.get('CUDA_VISIBLE_DEVICES', 'cpu')}:pid{os.getpid()}"


GUARD_STALE = 120.0   # 넘겨받기 표시(.takeover-*)가 이만큼 오래되면 남긴 worker 가 죽은 것으로 본다


class Leases:
    def __init__(self, runs, *, code="unknown", worker=None, beat=60., stale=900., max_failures=2, read_only=False):
        self.root, self.failures, self.read_only = Path(runs) / ".leases", Path(runs) / ".failures", read_only
        for folder in (self.root, self.failures):
            try:
                folder.mkdir(parents=True, exist_ok=True)
            except OSError:
                if not read_only:     # status 는 쓸 수 없는 WORK 도 보여 준다
                    raise
        self.code, self.worker = code, worker or worker_name()
        self.beat, self.stale, self.max_failures = beat, stale, max_failures

    def _now(self):
        """파일 서버의 지금: 방금 이 폴더에 만든 파일의 수정 시각. 노드 시계가 앞서 있으면 산 lease 가 오래돼 보인다."""
        probe = self.root / f".clock-{uuid.uuid4().hex}"
        try:
            probe.touch()
            try:
                return probe.stat().st_mtime
            finally:
                probe.unlink(missing_ok=True)
        except OSError:
            if not self.read_only:
                raise
            return time.time()

    def _age(self, path):
        for p in (path / "owner.json", path):
            try:
                written = p.stat().st_mtime
            except OSError as error:
                storage.reraise(error)
                continue
            return self._now() - written
        return None

    def _dead_local(self, path):
        return gone(read_json(path / "owner.json"))

    def _held(self, path):
        age = self._age(path)
        return (age is None or age <= self.stale) and not self._dead_local(path)

    def acquire(self, task_id):
        path = self.root / task_id.replace("/", "~")
        if path.exists():
            if self._held(path):
                return None
            guard = self.root / f".takeover-{path.name}"
            try:
                guard.mkdir()
            except FileExistsError:
                try:
                    if self._now() - guard.stat().st_mtime > GUARD_STALE:
                        guard.rmdir()     # 넘겨받던 worker 가 그 사이 죽어 남긴 표시: 다음 바퀴에 다시 시도
                except OSError:
                    pass
                return None
            try:
                if path.exists() and self._held(path):   # 방금 다른 worker 가 가져갔다
                    return None
                for _ in range(3):        # 깨어난 옛 주인의 heartbeat 가 지우는 중인 폴더에 파일을 쓸 수 있다
                    shutil.rmtree(path, ignore_errors=True)
                    if not path.exists():
                        break
                try:
                    path.mkdir()
                except FileExistsError:   # worker 를 죽이지 않고 다음 바퀴에 다시 시도
                    return None
            finally:
                try:
                    guard.rmdir()
                except FileNotFoundError:     # 저장소가 느려 GUARD_STALE 이 지났고 다른 worker 가 치웠다
                    pass
            return self._lease(path)
        try:
            path.mkdir()
        except FileExistsError:
            return None
        return self._lease(path)

    def _lease(self, path):
        try:
            return Lease(self, path)
        except OSError:               # 주인 없는 폴더를 남기면 stale 시간 동안 작업이 막힌다
            shutil.rmtree(path, ignore_errors=True)
            raise

    # ---------- 실패 ----------
    def _fail_path(self, task_id):
        return self.failures / (task_id.replace("/", "~") + ".json")

    def _failures(self, task_id):
        rec = read_json(self._fail_path(task_id))
        rec = rec if isinstance(rec, dict) else {}
        listed = rec.get("failures")
        return {**rec, "failures": [f for f in listed if isinstance(f, dict)] if isinstance(listed, list) else []}

    def failure_count(self, task_id):
        rec = self._failures(task_id)
        return len(counted(f for f in rec["failures"] if f.get("code") == self.code and not f.get("reopened")))

    # ---------- 고장 난 노드 ----------
    def beat_worker(self):
        """runs/.workers/<worker>.json 을 beat 초마다 다시 쓴다: 다른 노드가 살아 있는지 알기 위한 것."""
        self._wstop = threading.Event()

        def loop():
            while True:
                try:
                    write_json(self._worker_file(), {"worker": self.worker, "at": time.time(), **myself()})
                except OSError:
                    pass
                if self._wstop.wait(self.beat):
                    return
        self._wthread = threading.Thread(target=loop, daemon=True)
        self._wthread.start()

    def end_worker(self):
        self._wstop.set()
        self._wthread.join(timeout=5)
        try:
            self._worker_file().unlink(missing_ok=True)
        except OSError:                   # 3 beat 뒤에는 어차피 산 worker 로 보지 않는다
            pass

    def _worker_file(self):
        folder = self.root.parent / ".workers"
        folder.mkdir(exist_ok=True)
        return folder / (self.worker.replace("/", "_").replace(":", "_") + ".json")

    def others(self):
        """지금 살아 있는 다른 worker 이름."""
        return [rec["worker"] for rec in self._others()]

    def _others(self):
        out, now = [], None
        for f in (self.root.parent / ".workers").glob("*.json"):
            rec = read_json(f)
            if not isinstance(rec, dict) or rec.get("worker") in (None, self.worker) or gone(rec):
                continue
            now = self._now() if now is None else now
            try:
                if now - f.stat().st_mtime <= 3 * self.beat:
                    out.append(rec)
            except FileNotFoundError:      # 방금 끝난 worker
                pass
        return out

    def left_to_others(self, task_id):
        """마지막 실패가 이 노드였고 다른 노드가 살아 있으면(없으면 이 GPU 였고 이 노드의 다른 worker 가 살아 있으면)
        다음 시도를 넘긴다. 마지막 실패만 보므로 두 노드가 서로 미루지 않는다. hostname 이 같은 컨테이너 둘은 다른 노드다."""
        rec = self._failures(task_id)
        last = next((f for f in reversed(rec.get("failures", [])) if f.get("code") == self.code), None)
        host, slot = (lambda r: str(r.get("worker")).split(":")[0]), (lambda r: str(r.get("worker")).split(":")[:2])
        me = {"worker": self.worker, "node": node_id()}
        # 옛 코드의 기록에는 node 가 없다: hostname 만 비교한다
        here = lambda r: host(r) == host(me) and (r.get("node") or me["node"]) == me["node"]
        if last is None or not here(last):
            return False
        others = self._others()
        return any(not here(r) for r in others) or (slot(last) == slot(me) and any(slot(r) != slot(me) for r in others))

    def stopped(self, task_id):
        count = self.failure_count(task_id)
        if not count:
            return False
        rec = self._failures(task_id)
        live = [f for f in rec.get("failures", []) if f.get("code") == self.code and not f.get("reopened")]
        return count >= self.retry_limit(live)

    def retry_limit(self, live):
        from .h100_recovery import retry_limit
        reason = next((f.get("error") for f in reversed(live) if not f.get("node_fault")), "")
        return retry_limit(reason, self.max_failures)

    def record_failure(self, task_id, error, node_fault=None):
        """node_fault: GPU 검사가 이 노드의 고장이라고 한 이유. 기록은 남기고 작업의 실패로 세지 않는다(gpu_check.counted)."""
        p = self._fail_path(task_id)
        rec, error = self._failures(task_id), str(error)
        first = first_error(error.rsplit(CAUSE, 1)[-1].splitlines())
        rec["failures"].append({"code": self.code, "worker": self.worker, "at": time.time(), "error": error[-2000:],
                                **({"node": node_id()} if node_id() else {}),
                                **({"first": first} if first else {}),
                                **({"node_fault": node_fault} if node_fault else {})})
        write_json(p, rec)

    def restart_failed(self, max_restarts=2):
        """run.sh 가 켜질 때마다 부른다: 사람이 따로 칠 명령이 없다. 이 코드로 STOPPED 된 작업을 max_restarts 번까지 다시
        연다. 기록은 지우지 않는다(지우면 늘 실패하는 작업이 노드가 켜질 때마다 돈다, a9ce5db). gate 로 멈춘 작업은
        저장된 답이 같아 결과도 같으므로 새 코드에서만 다시 돈다. 반환: {"reopened": n, "kept": n}"""
        out = {"reopened": 0, "kept": 0}
        for path in self.failures.glob("*.json"):
            rec = self._failures(path.stem)
            mine = [f for f in rec.get("failures", []) if f.get("code") == self.code]
            live = [f for f in mine if not f.get("reopened")]
            if len(counted(live)) < self.retry_limit(live):
                continue
            used = rec.setdefault("restarts", {}).get(self.code, 0)
            if (used >= max_restarts or str(live[-1].get("error")).startswith("GateStop")
                    or self.retry_limit(live) < self.max_failures):
                out["kept"] += 1
                continue
            for f in live:
                f["reopened"] = True
            rec["restarts"][self.code] = used + 1
            write_json(path, rec)
            out["reopened"] += 1
        return out


CAUSE = "first error in the log: "       # children.run 이 자식 로그에서 찾은 원인 앞에 적는 말
ERROR_LINE = re.compile(r"^(?:\[\w+\]:? ?)?(?:[\w.]+\.)?\w*(?:Error|Exception|Interrupt|Exit|Stop|Fault|Stalled)\b(?::|$)")
LOG_PREFIX = re.compile(r"\x1b\[[0-9;]*m|^\([^()]*pid=\d+[^()]*\) ?")     # 색, ray 가 줄 앞에 붙이는 "(이름 pid=1) "


def first_error(lines):
    """첫 진짜 오류 줄. torchrun 의 요약(ChildFailedError)은 원인이 아니다. 없으면 빈 문자열."""
    for line in lines:
        line = LOG_PREFIX.sub("", LOG_PREFIX.sub("", line)).rstrip()
        if ERROR_LINE.match(line) and "ChildFailedError" not in line:
            return line[:400]
    return ""


class Lease:
    def __init__(self, leases, path):
        self.leases, self.path, self.token = leases, path, uuid.uuid4().hex
        self._stop = threading.Event()
        self._write()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _write(self):
        write_json(self.path / "owner.json", {"worker": self.leases.worker, "code": self.leases.code, "at": time.time(),
                                               "token": self.token, **myself()})

    def lost(self):
        return not confirmed(self.path, self.token)     # 읽을 수 없는 owner 는 공유 폴더에 써도 된다는 뜻이 아니다

    def _loop(self):
        while not self._stop.wait(self.leases.beat):
            mine = owns(self.path, self.token)
            if mine is False:
                return                # 빼앗김: 새 주인의 owner.json 을 덮어쓰지 않는다
            try:
                if mine:
                    self._write()
            except OSError:
                try:                  # 가득 찬 저장소에서도 시각은 바뀐다: 저장을 기다리는 산 작업을 빼앗기지 않게
                    os.utime(self.path / "owner.json")
                except OSError:
                    pass

    def release(self):
        self._stop.set()
        self._thread.join(timeout=10)     # 지우는 중에 heartbeat 가 쓰면 폴더가 되살아나 stale 시간 동안 작업이 막힌다
        for left in range(4, -1, -1):
            mine = owns(self.path, self.token)
            if mine is False:
                return                # 남의 lease 폴더는 건드리지 않는다
            if mine:
                shutil.rmtree(self.path, ignore_errors=True)
                if not self.path.exists():
                    return
            if left:                  # 저장소가 잠시 끊김. 끝내 모르면 그대로 둔다: stale 시간 뒤에 풀린다
                time.sleep(0.5)
