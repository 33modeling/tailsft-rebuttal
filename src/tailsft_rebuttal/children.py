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
import threading
import time
from pathlib import Path

from . import gpu_check, lease, resume, storage
from .resume import Interrupted

INTERRUPTED = 75
LEASE_CHECK = 10.0   # seconds between looks at who owns the task while children run
# A child that hangs inside a GPU call never exits, and the worker's lease heartbeat goes on, so no other node takes the
# task. Healthy children print or save at least every few minutes; after this many seconds without either, the task
# fails (counted like any failure: the next try goes to another live node). 0 turns it off.
STALL_SECONDS = float(os.environ.get("TAILSFT_REBUTTAL_STALL_SECONDS", "7200"))
READ_WAIT = 5.0    # seconds to read the environments of all processes; normally far below one
KILL_WAIT = 60.0   # seconds for a killed child to go away
# Every GPU the node had when run.sh tested it, comma separated (set by run.sh, else by the worker at its start). Tasks
# use this list and not a new count: a GPU that is lost later makes the task fail instead of running on fewer.
NODE_GPUS = "TAILSFT_REBUTTAL_GPUS"
_unwritten = {}    # {task folder: text} of STOP files that could not be written yet
_stuck = {}        # {pid: start time} of children that did not end after SIGKILL
OWN_FILES = {"progress.json", "STOP"}   # written by the worker itself, not a sign of life of the children


class Stalled(RuntimeError):
    """The children printed and saved nothing for the stall limit."""


def stop_file(folder):
    return Path(folder) / "STOP"


def ask_stop(folder, text):
    """Write the STOP file. When the storage is cut off, run() tries again at its next look."""
    _unwritten.pop(str(folder), None)
    try:
        stop_file(folder).write_text(text)
    except OSError as error:
        if not storage.fault(error):
            raise
        _unwritten[str(folder)] = text
        storage.waiting(error, "writing the STOP file")


def should_stop(folder):
    return stop_file(folder).exists()


class StopOnSignal:
    """Inside the block, SIGTERM/SIGINT/SIGHUP write the STOP file instead of killing the worker."""

    def __init__(self, folder):
        self.folder, self._old, self.signal = Path(folder), {}, None

    def _on(self, signum, frame):
        self.signal = signal.Signals(signum).name
        resume._asked.append(self.signal)
        ask_stop(self.folder, self.signal)

    def __enter__(self):
        _unwritten.pop(str(self.folder), None)
        stop_file(self.folder).unlink(missing_ok=True)
        for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGUSR1):
            self._old[s] = signal.signal(s, self._on)
        return self

    def __exit__(self, kind, *rest):
        for s, h in self._old.items():
            signal.signal(s, h)
        if self.signal and kind and issubclass(kind, Exception) and not issubclass(kind, Interrupted):
            raise Interrupted(self.signal)   # stopped while a failed task was ended: the worker must end, not go on
        return False


def gpu_ids():
    value = os.environ.get(NODE_GPUS) or os.environ.get("CUDA_VISIBLE_DEVICES")
    if value is not None:
        return [x.strip() for x in value.split(",") if x.strip() and x.strip() != "-1"]
    return [str(i) for i in range(len(gpu_check.smi_ids()))]


def tail(path, n=3000, start=0):
    """The last n bytes of a log, nothing before byte `start`."""
    try:
        data = Path(path).read_bytes()[start:]
    except OSError:
        return ""
    return data[-n:].decode(errors="replace")


def first_error(path, start=0):
    """The first real error line of a log after byte `start`: a summary of torchrun or ray, or the errors of the other ranks,
    can push it out of the tail."""
    try:
        with open(path, "rb") as log:
            log.seek(start)
            return lease.first_error(line.decode(errors="replace") for line in log)
    except OSError:
        return ""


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
                f = (entry / "stat").read_text(errors="replace").rsplit(")", 1)[1].split()
            except (OSError, IndexError):
                continue
            if f[0] not in "ZX":
                out[int(entry.name)] = (int(f[1]), f[19])
    return out


def descendants(*pids):
    """{pid: start time} of every process below pids. torchrun starts each rank in a session of its own, so a signal to
    torchrun's process group does not reach the ranks, and they keep the GPU memory after torchrun is gone."""
    table, out, level = process_table(), {}, set(pids)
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


def end_left(found):
    """End what is left of the processes once seen below the children. A child that crashed or was killed cannot end its
    own (torchrun its ranks, a generator its vLLM engine), and nothing links them to it any more."""
    table = process_table()
    found = {**found, **descendants(*[p for p, began in found.items() if p in table and table[p][1] == began])}
    until = time.monotonic() + KILL_WAIT
    left = kill_left(found)
    while left and time.monotonic() < until:
        time.sleep(0.2)
        left = kill_left(found)
    return {p: found[p] for p in left}


def stuck():
    """Children of earlier runs that are still there after SIGKILL."""
    table = process_table()
    return [p for p, began in _stuck.items() if p in table and table[p][1] == began]


def marked(text):
    """{pid: start time} of the processes that got a lease handle starting with `text` from a worker. The environment of
    a process stuck in the GPU driver may not be readable at all (the read hangs): threads, which are left behind then."""
    mark, found = f"\0{lease.LEASE_ENV}={text}".encode(), {}
    todo = iter(list(process_table().items()))

    def look():
        for pid, (_, began) in todo:
            try:
                if mark in b"\0" + Path(f"/proc/{pid}/environ").read_bytes():
                    found[pid] = began
            except OSError:       # ended, or another user's
                continue
    for _ in range(8):            # one more for each process that cannot be read
        t = threading.Thread(target=look, daemon=True)
        t.start()
        t.join(READ_WAIT)
        if not t.is_alive():
            break
    return dict(found)


def end_orphans(leases_dir):
    """End the GPU children of a worker of this queue that was killed (nothing ended them; they still hold the GPUs).
    Only for the holder of the node lock: then no live worker of this node owns them. Returns the pids still there."""
    found = marked(f"{leases_dir}/")
    if found:
        print(f"ending {len(found)} processes left by a killed worker", flush=True)
    return sorted(end_left(found))


def run(jobs, folder, *, grace=1200, poll=5.0, on_poll=None, stall=None):
    """jobs: [(name, argv, env)]. Runs them together, each in its own process group, logs in folder/logs/<name>.log.
    Raises Interrupted when stopped (or a child exits 75), RuntimeError when a child fails, Stalled when none of them
    printed or saved anything for `stall` seconds (STALL_SECONDS). When another worker took the
    task (lease.LeaseLost) the children are ended at once, without a save: the new owner writes the same files."""
    folder = Path(folder)
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    procs, starts, seen, handle = [], {}, {}, lease.handle()

    def look():
        seen.update(descendants(*[p.pid for _, p, _ in procs if p.returncode is None]))   # a reaped pid may be another's
    stop_seen = None
    stall = STALL_SECONDS if stall is None else stall
    began = time.time()
    try:
        for name, argv, env in jobs:   # inside: when one cannot start, those already running must end
            log = open(folder / "logs" / f"{name}.log", "ab")
            log.write(f"\n=== start {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(map(str, argv))}\n".encode())
            log.flush()
            starts[name] = log.tell()   # the log also holds earlier starts, on other nodes too: their errors are not this one's
            procs.append((name, subprocess.Popen(list(map(str, argv)), env={**env, **handle}, stdout=log, stderr=subprocess.STDOUT,
                                                 start_new_session=True), log))
        while True:
            lease.check()            # before anything is written: the STOP file belongs to the task's owner
            if str(folder) in _unwritten:
                ask_stop(folder, _unwritten[str(folder)])
            look()
            alive = [p for _, p, _ in procs if p.poll() is None]
            failed = [(n, p.returncode) for n, p, _ in procs if p.poll() not in (None, 0, INTERRUPTED)]
            if failed and alive and stop_seen is None:
                ask_stop(folder, "child failed")   # let the others save and leave
                stop_seen = time.monotonic()
            if not alive:
                break
            if should_stop(folder) and stop_seen is None:
                stop_seen = time.monotonic()
            if stop_seen is not None and time.monotonic() - stop_seen > grace:
                left = [n for n, p, _ in procs if p.poll() is None and p.pid in kill_tree(p)]
                if left:             # it would never leave this loop
                    why = stop_file(folder).read_text() if should_stop(folder) else "child failed"
                    raise Stalled(f"{', '.join(left)} did not end after SIGKILL") if why == "child failed" else Interrupted(why)
            if stall > 0 and stop_seen is None:   # kept: files that cannot be read for a moment are not hours of silence
                began = max(began, last_sign(folder))
            quiet = time.time() - began if stall > 0 and stop_seen is None else 0
            if quiet > max(stall, 0):
                names = [n for n, p, _ in procs if p in alive]
                raise Stalled(f"no output and nothing saved for {quiet / 60:.0f} min; ended {', '.join(names)}; log tail:\n"
                              f"{tail(folder / 'logs' / f'{names[0]}.log', start=starts[names[0]])}")
            if on_poll:
                try:
                    on_poll()
                except OSError as error:   # the children go on; the next look tries again
                    if not storage.fault(error):
                        raise
                    storage.waiting(error, "recording the progress")
                else:
                    storage.ok()
            until = time.monotonic() + poll
            while time.monotonic() < until:
                time.sleep(min(LEASE_CHECK, max(0.0, until - time.monotonic())))
                look()
                lease.check()
    finally:
        for _, p, log in procs:
            if p.poll() is None:
                began_at = process_table().get(p.pid, (0, None))[1]
                if p.pid in kill_tree(p):
                    seen[p.pid] = began_at
            log.close()
        if handle:                   # also what a child started after the last look, before it died
            seen.update(marked(handle[lease.LEASE_ENV]))
        left = end_left(seen)
        if left:   # stuck in the GPU driver: not even SIGKILL ends it now
            _stuck.update(left)
            print(f"processes {sorted(left)} did not end after SIGKILL; this node's GPU may be broken", flush=True)
    codes = {n: p.returncode for n, p, _ in procs}
    bad = {n: c for n, c in codes.items() if c not in (0, INTERRUPTED)}
    if bad and not (should_stop(folder) and stop_file(folder).read_text() != "child failed"
                    and all(c < 0 for c in bad.values())):
        name = next(iter(bad))
        log = folder / "logs" / f"{name}.log"
        cause = first_error(log, starts[name])
        text = f"{name} exited {bad[name]}; log tail:\n{tail(log, start=starts[name])}" + (f"\n{lease.CAUSE}{cause}" if cause else "")
        if storage.in_text(cause):   # not the task's fault: the worker waits and goes on from the last save
            raise OSError(storage.in_text(cause), text)
        raise RuntimeError(text)
    if any(c != 0 for c in codes.values()) or should_stop(folder):
        raise Interrupted(stop_file(folder).read_text() if should_stop(folder) else "child stopped")
    return codes
