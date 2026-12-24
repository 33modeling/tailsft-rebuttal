"""GPU child processes of a task, and how a stop reaches them.

A task that uses the node's GPUs runs child processes (torchrun for SFT, one vLLM generator per GPU, verl for GRPO).
A stop (SIGTERM/SIGINT/SIGHUP to the worker) does not go to the children as a signal: the worker writes a STOP file in
the task folder; children check it at their next save point (SFT: after an optimizer step; generation: after a
chunk), save, and exit with INTERRUPTED (75). torchrun gives its workers only 30 s after a signal, too short to save
7B weights and optimizer state. After `grace` seconds the worker kills the remaining process groups.
Exit codes: 0 done, 75 stopped and saved (not a failure, POLICY R5), anything else a failure with the log tail."""
from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path

from . import lease
from .resume import Interrupted

INTERRUPTED = 75
LEASE_CHECK = 10.0   # seconds between looks at who owns the task while children run


def stop_file(folder):
    return Path(folder) / "STOP"


def should_stop(folder):
    return stop_file(folder).exists()


class StopOnSignal:
    """Inside the block, SIGTERM/SIGINT/SIGHUP write the STOP file instead of killing the worker."""

    def __init__(self, folder):
        self.folder, self._old, self.signal = Path(folder), {}, None

    def _on(self, signum, frame):
        self.signal = signal.Signals(signum).name
        stop_file(self.folder).write_text(self.signal)

    def __enter__(self):
        stop_file(self.folder).unlink(missing_ok=True)
        for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
            self._old[s] = signal.signal(s, self._on)
        return self

    def __exit__(self, *exc):
        for s, h in self._old.items():
            signal.signal(s, h)
        return False


def gpu_count():
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis:
        return len([x for x in vis.split(",") if x.strip()])
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return 0
    return sum(1 for line in out.splitlines() if line.startswith("GPU "))


def gpu_ids():
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis:
        return [x.strip() for x in vis.split(",") if x.strip()]
    return [str(i) for i in range(gpu_count())]


def tail(path, n=3000):
    try:
        data = Path(path).read_bytes()
    except OSError:
        return ""
    return data[-n:].decode(errors="replace")


def run(jobs, folder, *, grace=1200, poll=5.0, on_poll=None):
    """jobs: [(name, argv, env)]. Runs them together, each in its own process group, logs in folder/logs/<name>.log.
    Raises Interrupted when stopped (or a child exits 75), RuntimeError when a child fails. When another worker took the
    task (lease.LeaseLost) the children are ended at once, without a save: the new owner writes the same files."""
    folder = Path(folder)
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    procs = []
    for name, argv, env in jobs:
        log = open(folder / "logs" / f"{name}.log", "ab")
        log.write(f"\n=== start {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(map(str, argv))}\n".encode())
        log.flush()
        procs.append((name, subprocess.Popen(list(map(str, argv)), env={**env, **lease.handle()}, stdout=log, stderr=subprocess.STDOUT,
                                             start_new_session=True), log))
    stop_seen = None
    try:
        while True:
            lease.check()            # before anything is written: the STOP file belongs to the task's owner
            alive = [p for _, p, _ in procs if p.poll() is None]
            failed = [(n, p.returncode) for n, p, _ in procs if p.poll() not in (None, 0, INTERRUPTED)]
            if failed and alive and stop_seen is None:
                stop_file(folder).write_text("child failed")   # let the others save and leave
                stop_seen = time.monotonic()
            if not alive:
                break
            if should_stop(folder) and stop_seen is None:
                stop_seen = time.monotonic()
            if stop_seen is not None and time.monotonic() - stop_seen > grace:
                for _, p, _ in procs:
                    if p.poll() is None:
                        try:
                            os.killpg(p.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
            if on_poll:
                on_poll()
            until = time.monotonic() + poll
            while time.monotonic() < until:
                time.sleep(min(LEASE_CHECK, max(0.0, until - time.monotonic())))
                lease.check()
    finally:
        for _, p, log in procs:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()
            log.close()
    codes = {n: p.returncode for n, p, _ in procs}
    bad = {n: c for n, c in codes.items() if c not in (0, INTERRUPTED)}
    if bad and not (should_stop(folder) and stop_file(folder).read_text() != "child failed"
                    and all(c < 0 for c in bad.values())):
        name = next(iter(bad))
        raise RuntimeError(f"{name} exited {bad[name]}; log tail:\n{tail(folder / 'logs' / f'{name}.log')}")
    if any(c != 0 for c in codes.values()) or should_stop(folder):
        raise Interrupted(stop_file(folder).read_text() if should_stop(folder) else "child stopped")
    return codes
