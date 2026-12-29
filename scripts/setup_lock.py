"""Short, serialized setup-lock updates. Uses only the standard library, before the shared venv exists."""
import fcntl
import os
from pathlib import Path
import sys
import time
import uuid

STALE = 300


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def node_id():
    """This container: boot id and pid namespace. A pid says something only where this is the same (as lease.node_id)."""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip() + "/" + os.readlink("/proc/self/ns/pid")
    except OSError:
        return "-"


def started(pid):
    """Start time of a process; "-" when it is gone."""
    try:
        return Path(f"/proc/{int(pid)}/stat").read_text(errors="replace").rsplit(")", 1)[1].split()[19]
    except (OSError, ValueError, IndexError):
        return "-"


def server_now(work):
    """The clock of the file server (mtime of a file just written there), which also stamped the lock; not this node's."""
    probe = work / f".setup.clock-{uuid.uuid4().hex}"
    probe.touch()
    try:
        return probe.stat().st_mtime
    finally:
        probe.unlink(missing_ok=True)


def change(work, host, pid, action, token, code=None):
    lock = work / ".setup.lock"
    owner = lock / "owner"
    identity = f"{host} {token} {node_id()} {started(pid)} {pid}"
    # Never remove this guard file. It protects the compare-and-update only,
    # and the kernel releases its lock when the process dies.
    with (work / ".setup.guard").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        try:
            with owner.open() as stream:
                current = stream.read().strip()
                modified = os.fstat(stream.fileno()).st_mtime
        except FileNotFoundError:
            current = None
            modified = lock.stat().st_mtime if lock.exists() else None
        if action == "take":
            if modified is not None:
                # Another container can have the same host name. Older launchers wrote "host pid" or "host token pid": only
                # their age decides. An empty directory has its own clock.
                parts = (current or "").split()
                dead = (len(parts) == 5 and parts[2] == node_id() != "-" and started(parts[4]) != parts[3])
                if not dead and server_now(work) - modified < STALE:
                    return False
                if current is not None:
                    owner.unlink()
                lock.rmdir()
            lock.mkdir()
            with owner.open("x") as stream:
                stream.write(identity + "\n")
            return True
        if current != identity:
            return False
        if action == "release":
            owner.unlink()
            lock.rmdir()
        elif action == "publish":
            temp = work / f".setup.done.{token}"
            temp.write_text(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} {code} {host}\n")
            temp.replace(work / ".setup.done")
        elif action == "beat":
            if os.getppid() != pid:
                return False
            os.utime(owner)
        elif action != "check":
            raise ValueError(action)
        return True


def heartbeat(work, host, pid, token, interval=30):
    while os.getppid() == pid and change(work, host, pid, "beat", token):
        time.sleep(interval)


def main(work, host, pid, action, *args):
    work, pid = Path(work), int(pid)
    if action == "take":
        token = uuid.uuid4().hex
        while alive(pid):
            if change(work, host, pid, "take", token):
                print(token)
                return 0
            print("setup is running on another launcher; waiting", file=sys.stderr, flush=True)
            time.sleep(15)
        return 1
    if action == "beat":
        heartbeat(work, host, pid, *args)
        return 0
    if not change(work, host, pid, action, *args):
        print("setup ownership changed; leaving the new lock alone", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
