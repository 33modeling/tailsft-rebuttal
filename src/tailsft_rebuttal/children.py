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
# A child that hangs inside a GPU call never exits, and the worker's lease heartbeat goes on, so no other node takes the
# task. Healthy children print or save at least every few minutes; after this many seconds without either, the task
# fails (counted like any failure: the next try goes to another live node). 0 turns it off.
STALL_SECONDS = float(os.environ.get("TAILSFT_REBUTTAL_STALL_SECONDS", "7200"))
KILL_WAIT = 60.0   # seconds for a killed child to go away
OWN_FILES = {"progress.json", "STOP"}   # written by the worker itself, not a sign of life of the children


class Stalled(RuntimeError):
    """The children printed and saved nothing for the stall limit."""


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
        for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGUSR1):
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


def last_sign(folder):
    """Newest write of the children: their logs, saved rows and steps, checkpoint folders (three levels deep)."""
    newest, level = 0.0, [Path(folder)]
    for _ in range(3):
        below = []
        for d in level:
            try:
                with os.scandir(d) as entries:
                    for e in entries:
                        try:
                            if e.name not in OWN_FILES:
                                newest = max(newest, e.stat().st_mtime)
                            if e.is_dir(follow_symlinks=False):
                                below.append(e.path)
                        except OSError:
                            continue
            except OSError:
                continue
        level = below
    return newest


def process_table():
    """{pid: (parent pid, start time)} from /proc."""
    out = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                f = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            except (OSError, IndexError):
                continue
            if f[0] not in "ZX":
                out[int(entry.name)] = (int(f[1]), f[19])
    return out


def descendants(pid):
    """{pid: start time} of every process below pid. torchrun starts each rank in a session of its own, so a signal to
    torchrun's process group does not reach the ranks, and they keep the GPU memory after torchrun is gone."""
    table, out, level = process_table(), {}, {pid}
    while level:
        level = {p for p, (parent, _) in table.items() if parent in level and p not in out}
        out.update({p: table[p][1] for p in level})
    return out


def kill_left(found):
    """SIGKILL to the processes of descendants() that still run (same pid and start time); returns them."""
    table = process_table()
    left = [p for p, began in found.items() if p in table and table[p][1] == began]
    for p in left:
        try:
            os.kill(p, signal.SIGKILL)
        except OSError:
            pass
    return left


def kill_tree(p):
    """End a child and everything below it; returns the pids still there after KILL_WAIT."""
    found = descendants(p.pid)
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    until = time.monotonic() + KILL_WAIT
    left = kill_left(found)
    while (left or p.poll() is None) and time.monotonic() < until:
        time.sleep(0.2)
        left = kill_left(found)
    return left + ([p.pid] if p.poll() is None else [])


def run(jobs, folder, *, grace=1200, poll=5.0, on_poll=None, stall=None):
    """jobs: [(name, argv, env)]. Runs them together, each in its own process group, logs in folder/logs/<name>.log.
    Raises Interrupted when stopped (or a child exits 75), RuntimeError when a child fails, Stalled when none of them
    printed or saved anything for `stall` seconds (STALL_SECONDS). When another worker took the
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
    stall = STALL_SECONDS if stall is None else stall
    began = time.time()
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
                        kill_tree(p)
            quiet = time.time() - max(began, last_sign(folder)) if stall > 0 and stop_seen is None else 0
            if quiet > max(stall, 0):
                names = [n for n, p, _ in procs if p in alive]
                raise Stalled(f"no output and nothing saved for {quiet / 60:.0f} min; ended {', '.join(names)}; log tail:\n"
                              f"{tail(folder / 'logs' / f'{names[0]}.log')}")
            if on_poll:
                on_poll()
            until = time.monotonic() + poll
            while time.monotonic() < until:
                time.sleep(min(LEASE_CHECK, max(0.0, until - time.monotonic())))
                lease.check()
    finally:
        for _, p, log in procs:
            if p.poll() is None:
                left = kill_tree(p)
                if left:   # stuck in the GPU driver: not even SIGKILL ends it now
                    print(f"processes {left} did not end after SIGKILL; this node's GPU may be broken", flush=True)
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
