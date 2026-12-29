"""Setup lock takeover with synthetic owners, on a temporary volume."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import setup_lock as lock  # noqa: E402


class SetupLock(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.work = Path(tmp.name)
        self.folder = self.work / ".setup.lock"
        self.owner = self.folder / "owner"
        self.pid = os.getpid()

    def action(self, action, token="mine", *args):
        return lock.change(self.work, "node", self.pid, action, token, *args)

    def test_empty_lock_has_five_minute_expiry(self):
        self.folder.mkdir()
        mtime = self.folder.stat().st_mtime
        with mock.patch.object(lock, "server_now", return_value=mtime + 299):
            self.assertFalse(self.action("take"))
        with mock.patch.object(lock, "server_now", return_value=mtime + 300):
            self.assertTrue(self.action("take"))
        self.assertTrue(self.action("release"))

    def test_only_a_dead_owner_of_this_container_is_replaced_at_once(self):
        """Another container can have the same host name: its pid is not in this /proc, and it is alive."""
        self.folder.mkdir()
        for owner in (f"node {self.pid}", "node 2147483647", "node token 2147483647",      # older launchers
                      f"node token {lock.node_id()[:-1]}0] 5 2147483647",                 # another container
                      f"node token {lock.node_id()} {lock.started(self.pid)} {self.pid}"):   # alive here
            self.owner.write_text(owner + "\n")
            self.assertFalse(self.action("take"), owner)
        self.owner.write_text(f"node token {lock.node_id()} 5 {self.pid}\n")     # the pid now belongs to a younger process
        self.assertTrue(self.action("take"))
        self.assertTrue(self.action("publish", "mine", "rev"))
        self.assertIn(" rev ", (self.work / ".setup.done").read_text())

    def test_old_owner_cannot_refresh_publish_or_release(self):
        self.assertTrue(self.action("take"))
        os.utime(self.owner, (1, 1))
        self.assertTrue(self.action("take", "other"))
        now = self.owner.stat().st_mtime_ns
        with mock.patch.object(lock.os, "getppid", return_value=self.pid):
            self.assertFalse(self.action("beat"))
        self.assertFalse(self.action("publish", "mine", "rev"))
        self.assertFalse(self.action("release"))
        self.assertFalse((self.work / ".setup.done").exists())
        self.assertEqual(self.owner.stat().st_mtime_ns, now)
        self.assertTrue(self.action("release", "other"))

    def test_parent_exit_stops_refreshing(self):
        self.assertTrue(self.action("take"))
        os.utime(self.owner, (1, 1))
        with mock.patch.object(lock.os, "getppid", return_value=self.pid + 1):
            lock.heartbeat(self.work, "node", self.pid, "mine", interval=0)
        self.assertEqual(self.owner.stat().st_mtime, 1)
        self.assertTrue(self.action("take", "new"))

    def test_running_heartbeat_stops_when_owner_changes(self):
        self.assertTrue(self.action("take"))
        os.utime(self.owner, (1, 1))
        script = ("import setup_lock, os, sys; from pathlib import Path; "
                  "setup_lock.heartbeat(Path(sys.argv[1]), 'node', os.getppid(), 'mine', interval=0.05)")
        p = subprocess.Popen([sys.executable, "-c", script, str(self.work)], cwd=ROOT / "scripts")
        self.addCleanup(lambda: (p.kill(), p.wait(timeout=5)))
        deadline = time.monotonic() + 5
        while self.owner.stat().st_mtime == 1 and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertGreater(self.owner.stat().st_mtime, 1)
        self.assertTrue(self.action("release"))
        self.assertTrue(self.action("take", "new"))
        stamp = self.owner.stat().st_mtime_ns
        self.assertEqual(p.wait(timeout=5), 0)
        self.assertEqual(self.owner.stat().st_mtime_ns, stamp)
        self.assertTrue(self.action("release", "new"))


if __name__ == "__main__":
    unittest.main()
