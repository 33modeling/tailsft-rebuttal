"""One worker per node. Every task uses all GPUs of the node, and a task lease protects the task, not the GPUs: a second
worker on the same node would start another task on the same cards.

The lock is an flock on a node-local file (path from cluster_env.sh, never on the group volume: host names can repeat or
change). The kernel drops it when the worker process ends, so there is nothing stale to clear. The file names the
holder: pid, log file, code. Python subprocesses do not inherit the descriptor."""
from __future__ import annotations

import fcntl
import json
import os
import time
from pathlib import Path

PREFIX = "TAILSFT_REBUTTAL"
BUSY = 3        # exit code of a worker that found another one on this node
_held = None    # open descriptor of the lock while this process is the node's worker


def _path():
    p = os.environ.get(f"{PREFIX}_NODE_LOCK")
    return Path(p) if p else None


def _open(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    return os.open(path, os.O_RDWR | os.O_CREAT, 0o600)


def take():
    """True when this process is now the node's worker (or no lock file is configured: tests)."""
    global _held
    path = _path()
    if path is None:
        return True
    fd = _open(path)
    for left in range(4, -1, -1):       # a few tries: holder() of another process touches the lock for a moment
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if not left:
                os.close(fd)
                return False
            time.sleep(0.2)
    os.ftruncate(fd, 0)
    os.pwrite(fd, json.dumps({"pid": os.getpid(), "log": os.environ.get(f"{PREFIX}_WORKER_LOG", "-"),
                              "code": os.environ.get(f"{PREFIX}_CODE", "unknown")}).encode(), 0)
    _held = fd
    return True


def holder():
    """{"pid", "log", "code"} of the live worker of this node, or None."""
    path = _path()
    if path is None or not path.exists():
        return None
    fd = _open(path)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return None
    except BlockingIOError:
        for _ in range(20):
            try:
                return json.loads(os.pread(fd, 4096, 0))
            except ValueError:          # taken a moment ago, not written yet
                time.sleep(0.1)
        return {"pid": 0, "log": "-", "code": "?"}
    finally:
        os.close(fd)
