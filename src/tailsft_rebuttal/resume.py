"""긴 GPU 작업의 중간 저장과 재개 (패턴 출처: sft-diffusion-rl src/sdrl/resume.py).

막는 사고: V9-003(평가 4.2시간, 30번 넘게 재시작, 완료 0), V9-005, SDRL-002, OPD-RESUME-001, GEMMA-035,
V8-072·V9-002(찢긴 JSONL 마지막 줄), aba4ea3(비원자적 쓰기). POLICY R1.
- 결과는 JSONL 한 줄 = 한 행. 읽을 때 kill 로 찢긴 줄은 버린다. 덧붙일 때 마지막 줄이 찢겼으면 줄을 바꾼다.
- Saver: 행을 모았다가 save_seconds()(기본 1시간)마다 저장, SIGTERM/SIGINT/SIGHUP 이면 즉시 저장.
- 단일 JSON 은 임시 파일 → rename 으로만 쓴다.
"""
from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path

from . import h100_recovery as rec

PREFIX = "TAILSFT_REBUTTAL"


def save_seconds(default=3600, cost=None):
    from . import h100_ops as ops
    requested = min(default, float(os.environ.get(f"{PREFIX}_SAVE_SECONDS", default)))
    return 0 if requested <= 0 else min(requested, ops.interval(default=requested, save_seconds=cost))


_asked = []   # stop signals that reached this process inside a task


def stop_asked():
    """The stop signal this process got inside a task, else None. What the task raises on its way out can hide it (a lost
    lease, a storage error while saving or releasing), and the worker must still end instead of taking the next task."""
    return _asked[-1] if _asked else None


class EmergencyStop:
    """Direct signals to a rank or a grading process request a save at the next safe boundary."""
    def __init__(self):
        self.signal = None
        self._old = {}

    def __enter__(self):
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGUSR1):
            self._old[sig] = signal.signal(sig, self._stop)
        return self

    def _stop(self, signum, frame):
        self.signal = signal.Signals(signum).name
        _asked.append(self.signal)

    def __exit__(self, *exc):
        for sig, handler in self._old.items():
            signal.signal(sig, handler)


def read_lines(path):
    rows = []
    try:
        text = rec.io_retry(Path(path).read_bytes)
    except FileNotFoundError:
        return rows
    for line in text.splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue  # kill 로 찢긴 줄
    return rows


def append(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torn = False
    if path.exists() and path.stat().st_size:
        with open(path, "rb") as handle:
            handle.seek(-1, os.SEEK_END)
            torn = handle.read(1) != b"\n"
    with open(path, "a") as handle:
        handle.write(("\n" if torn else "") + "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
        handle.flush()
        os.fsync(handle.fileno())


def write_json(path, value, *, guard=None):
    return rec.io_retry(lambda: _write_json(path, value, guard), guard=guard)


def _write_json(path, value, guard):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    import uuid
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("x") as handle:
            json.dump(value, handle, indent=1, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        if guard:
            guard()
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def read_json(path, default=None):
    try:
        return json.loads(rec.io_retry(Path(path).read_bytes))
    except (FileNotFoundError, ValueError):
        return default


class Interrupted(Exception):
    """멈춤 신호(SIGTERM/SIGINT/SIGHUP): 실패가 아니라 중단. 실패 횟수에 넣지 않는다(R5)."""


class Saver:
    """행을 모아 save_seconds() 마다 path 에 덧붙인다. with 블록 안에서 멈춤 신호(SIGTERM/SIGINT/SIGHUP)가 오면
    표시만 해 두고, 다음 add()·check() 때 모은 행을 저장한 뒤 Interrupted 를 낸다. 신호 처리기 안에서 파일을 쓰지 않는
    이유: 쓰는 도중에 다시 쓰면 같은 행이 두 번 들어간다(템플릿 시험이 실제로 잡은 버그)."""

    def __init__(self, path, on_flush=None):
        self.path, self.rows, self.last = Path(path), [], time.monotonic()
        self.on_flush, self._old, self.signal = on_flush, {}, None

    def add(self, rows):
        self.rows += list(rows)
        if time.monotonic() - self.last >= save_seconds():
            self.flush()
        self.check()

    def check(self):
        if self.signal:
            self.flush()
            raise Interrupted(self.signal)

    def flush(self):
        if self.rows:
            rows, self.rows = self.rows, []
            append(self.path, rows)
            if self.on_flush:
                self.on_flush()
        self.last = time.monotonic()

    def _on_signal(self, signum, frame):
        self.signal = signal.Signals(signum).name
        _asked.append(self.signal)

    def __enter__(self):
        for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGUSR1):
            self._old[s] = signal.signal(s, self._on_signal)
        return self

    def __exit__(self, *exc):
        self.flush()
        for s, h in self._old.items():
            signal.signal(s, h)
        return False


def unique(rows, key="i"):
    """같은 key 가 두 번 있으면 처음 것만 (재개 때 겹쳐 쓴 행 방어)."""
    seen, out = set(), []
    for r in rows:
        if r.get(key) in seen:
            continue
        seen.add(r.get(key))
        out.append(r)
    return out
