"""An error of the shared storage (full, or cut off for a while) is not a failure of the task: wait and try again.
Past incidents: one ESTALE while the queue was scanned ended the worker; a full volume was counted against good tasks."""
from __future__ import annotations

import errno
import os
import re
import sys
import time

PREFIX = "TAILSFT_REBUTTAL"
ERRNOS = {errno.ENOSPC, errno.EDQUOT, errno.EIO, errno.ESTALE}
LONGEST_WAIT = 600.0
NODE_LOCAL = ("/tmp", "/var", "/dev", "/run", "/proc", "/sys")   # a full disk there is this node's, not the shared volume's
_waiting = False


def pause_seconds(tries=1):
    """Between two tries: the pause of the queue, doubled with every try up to LONGEST_WAIT."""
    pause = float(os.environ.get(f"{PREFIX}_WAIT_SECONDS", "30"))
    return max(pause, min(LONGEST_WAIT, pause * 2 ** min(tries - 1, 10)))


def fault(error):
    """The OSError of the storage behind an exception, or None. Exceptions wrapped by a library are followed to their cause."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        # a TimeoutError without a file name can be one of the network
        if isinstance(error, OSError) and (error.errno in ERRNOS or isinstance(error, TimeoutError) and error.filename is not None):
            return error
        error = error.__cause__ or error.__context__
    return None


def reraise(error):
    """For code that takes an OSError as "the file is not there": a storage error says nothing about the file."""
    if fault(error):
        raise error


def in_text(line):
    """The storage error named by an error line of a child process ("OSError: [Errno 28] No space left ..."), or None."""
    m = re.search(r"\[Errno (\d+)\]", line or "")
    if not m or int(m.group(1)) not in ERRNOS:
        return None
    path = re.search(r"'(/[^']*)'", line)
    if path and any(path.group(1) == d or path.group(1).startswith(d + "/") for d in NODE_LOCAL):
        return None
    return int(m.group(1))


def _say(text):
    try:
        print(f"{time.strftime('%H:%M:%S')} STORAGE {text}", file=sys.stderr, flush=True)
    except OSError:               # the log is on the same volume
        pass


def waiting(error, what):
    """Names the error once, not once per try; ok() prints one more line when the storage answers again."""
    global _waiting
    if not _waiting:
        _waiting = True
        _say(f"{what}: {type(error).__name__}: {error}. Waiting and trying again; not counted as a failure")


def ok():
    global _waiting
    if _waiting:
        _waiting = False
        _say("answers again")


def patient(call, what):
    """call(), repeated until it ends without a storage error."""
    tries = 0
    while True:
        try:
            value = call()
        except OSError as error:
            if not fault(error):
                raise
            tries += 1
            waiting(error, what)
            time.sleep(pause_seconds(tries))
        else:
            ok()
            return value
