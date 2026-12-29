"""Mistakes other projects had on the cluster and this one could still repeat (12-30), one test class per mistake. CPU only,
small fakes: no model, no download, no verl."""
import errno
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import fixture_exports as fixture  # noqa: E402
from tailsft_rebuttal import __main__ as M  # noqa: E402
from tailsft_rebuttal import analysis, checkpoints, children, data, evaluate, grader, grpo, lease, models, node_check  # noqa: E402
from tailsft_rebuttal import prompts, status, storage, study, tasks  # noqa: E402
from tailsft_rebuttal.lease import Leases  # noqa: E402
from tailsft_rebuttal.resume import append, read_json, write_json  # noqa: E402

CONFIG = json.loads((ROOT / "configs/experiment.json").read_text())
FIXTURE = ROOT / "tests/fixtures/template_experiment.json"
NOBODY = 2147483647     # above every pid


class Tmp(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(t.cleanup)
        self.tmp = Path(t.name)
        self.runs = self.tmp / "runs"
        env = mock.patch.dict(os.environ, {"TAILSFT_REBUTTAL_WAIT_SECONDS": "0.05"})
        env.start(); self.addCleanup(env.stop)

    def patch(self, *a, **k):
        p = mock.patch.object(*a, **k)
        self.addCleanup(p.stop)
        return p.start()


class SameHostName(Tmp):
    """Two containers with one host name: the pid of the other one is not in this /proc, and it is alive."""

    def other(self, **owner):
        a = Leases(self.runs, code="c", worker=f"{lease.worker_name().rsplit(':', 1)[0]}:pid{NOBODY}")
        held = a.acquire("sft/x")
        held._stop.set(); held._thread.join()
        record = read_json(held.path / "owner.json")
        write_json(held.path / "owner.json", {k: v for k, v in {**record, "pid": NOBODY, **owner}.items() if v is not None})

    def test_a_live_lease_of_another_container_is_left_alone(self):
        self.other(node="another-boot/pid:[1]")
        self.assertIsNone(Leases(self.runs).acquire("sft/x"))

    def test_a_record_without_identity_waits_for_its_age(self):
        self.other(node=None, pid=None, start=None)
        self.assertIsNone(Leases(self.runs).acquire("sft/x"))
        os.utime(self.runs / ".leases/sft~x/owner.json", (1, 1))
        self.assertIsNotNone(Leases(self.runs).acquire("sft/x"))

    def test_a_dead_owner_of_this_container_is_replaced_at_once(self):
        self.other()
        self.assertIsNotNone(Leases(self.runs).acquire("sft/x"))
        shutil.rmtree(self.runs)
        self.other(pid=os.getpid(), start=1)          # the pid now belongs to a younger process
        self.assertIsNotNone(Leases(self.runs).acquire("sft/x"))


    def test_a_failed_task_does_not_wait_for_ever_between_two_containers(self):
        """Each saw a failure of "this host" and another live worker of it, and left the task to that one."""
        a, b = (Leases(self.runs, code="c", worker=f"same:gpucpu:pid{i}", beat=60) for i in (1, 2))
        for leases, node in ((a, "x"), (b, "y")):
            with mock.patch.object(lease, "node_id", return_value=node):
                write_json(leases._worker_file(), {"worker": leases.worker, "at": time.time(), **lease.myself()})
        with mock.patch.object(lease, "node_id", return_value="x"):
            a.record_failure("sft/x", "ValueError: x")
            self.assertTrue(a.left_to_others("sft/x"))
        with mock.patch.object(lease, "node_id", return_value="y"):
            self.assertFalse(b.left_to_others("sft/x"))
        record = read_json(self.runs / ".failures/sft~x.json")          # written by older code: nobody may wait for ever
        del record["failures"][0]["node"]
        write_json(self.runs / ".failures/sft~x.json", record)
        write_json(a._worker_file(), {"worker": a.worker, "at": time.time()})
        with mock.patch.object(lease, "node_id", return_value="y"):
            self.assertFalse(b.left_to_others("sft/x"))


class NodeClock(Tmp):
    def test_the_age_of_a_lease_does_not_depend_on_the_clock_of_the_node(self):
        real = time.time
        for shift in (1000, -1000):
            with self.subTest(shift):
                shutil.rmtree(self.runs, ignore_errors=True)
                a = Leases(self.runs, code="c", worker="a:gpu0:pid1"); a.beat_worker()
                held = a.acquire("sft/x")
                b = Leases(self.runs, code="c", worker="b:gpu0:pid2")
                until = time.monotonic() + 10
                while not list((self.runs / ".workers").glob("*.json")) and time.monotonic() < until:
                    time.sleep(0.01)
                with mock.patch.object(time, "time", lambda: real() + shift):
                    self.assertIsNone(b.acquire("sft/x"))
                    self.assertEqual(b.others(), ["a:gpu0:pid1"])
                    os.utime(held.path / "owner.json", (real() - 950,) * 2)
                    self.assertIsNotNone(b.acquire("sft/x"), "a dead lease must still be taken")
                a.end_worker()


class UnreadableOwner(Tmp):
    """A worker that cannot confirm that the task is still its own neither writes nor releases."""

    def setUp(self):
        super().setUp()
        self.leases = Leases(self.runs, code="c", worker="a:gpu0:pid1", beat=0.05)
        self.lease = self.leases.acquire("sft/x")
        self.owner = self.lease.path / "owner.json"
        self.patch(lease, "DAMAGED_WAIT", 0.3)
        lease.set_current(self.lease); self.addCleanup(lease.set_current, None)

    def test_damaged_record(self):
        for text in ("{", "[]", "null"):
            self.owner.write_text(text)
            time.sleep(0.2)
            self.assertEqual(self.owner.read_text(), text, "refreshed a record it could not read")
            self.assertTrue(self.lease.lost())
            with self.assertRaises(lease.LeaseLost):
                lease.check()
        self.lease.release()
        self.assertTrue(self.owner.exists())

    def test_a_storage_error_is_waited_out(self):
        self.lease._stop.set(); self.lease._thread.join()
        real, left = Path.read_text, [2]

        def cut_off(path, *a, **k):
            if path == self.owner and left[0]:
                left[0] -= 1
                raise OSError(errno.ESTALE, "Stale file handle", str(path))
            return real(path, *a, **k)
        with mock.patch.object(Path, "read_text", cut_off):
            lease.check()
            left[0] = 2
            self.assertFalse(self.lease.lost())
        with mock.patch.object(Path, "read_text", side_effect=OSError(errno.ESTALE, "x")), mock.patch.object(lease, "STORAGE_WAIT", 0.2), \
                self.assertRaises(lease.LeaseLost):
            lease.check()


class Queue(Tmp):
    """The real worker loop with a fake task body."""

    def setUp(self):
        super().setUp()
        self.tasks = [{"id": f"sft/{i}", "kind": "sft", "after": []} for i in range(4)]
        self.started, self.done = [], set()
        self.patch(M.T, "is_done", lambda runs, t: t["id"] in self.done)
        self.patch(M, "node_fault", return_value=None)
        self.leases = Leases(self.runs, code="c", worker="n1:gpucpu:pid1")

    def go(self, body=lambda t: None, wait=True):
        def run(runs, t, code):
            self.started.append(t["id"])
            body(t)
            self.done.add(t["id"])
        with mock.patch.object(M.T, "run", run):
            return M.worker(self.runs, {"tasks": self.tasks}, self.leases, wait)

    def test_a_storage_error_neither_ends_the_worker_nor_counts(self):
        for number in (errno.ESTALE, errno.EIO, errno.ENOSPC, errno.EDQUOT):
            with self.subTest(errno.errorcode[number]):
                self.started.clear(); self.done.clear()
                acquire, left = Leases.acquire, {"scan": 2, "sft/0": 3, "sft/1": 1}

                def broken(key):
                    if left.get(key):
                        left[key] -= 1
                        raise OSError(number, "storage")

                def take(leases, task_id):
                    broken("scan")
                    return acquire(leases, task_id)
                with mock.patch.object(Leases, "acquire", take):
                    self.assertEqual(self.go(lambda t: broken(t["id"])), 0)
                self.assertEqual(self.started.count("sft/0"), 4)
                self.assertEqual(self.done, {t["id"] for t in self.tasks})
                self.assertEqual(list((self.runs / ".failures").glob("*")), [])
                self.assertEqual(list((self.runs / ".leases").glob("*")), [])

    def test_a_failure_is_recorded_once_the_storage_answers(self):
        real, left = lease.write_json, [2]

        def full(path, value, **k):
            if ".failures" in str(path) and left[0]:
                left[0] -= 1
                raise OSError(errno.ENOSPC, "full")
            return real(path, value, **k)

        def body(t):
            if t["id"] == "sft/0" and self.started.count("sft/0") == 1:
                raise ValueError("a bug")
        with mock.patch.object(lease, "write_json", full):
            self.assertEqual(self.go(body), 0)
        self.assertEqual((left, self.leases.failure_count("sft/0")), ([0], 1))

    def test_a_child_that_met_a_full_volume_is_not_a_failure(self):
        code = "import sys; sys.exit('OSError: [Errno 28] No space left on device: ' + repr(sys.argv[1]))"

        def body(where, times):
            def run(t):
                if t["id"] == "sft/0" and self.started.count("sft/0") <= times:
                    children.run([("w", [sys.executable, "-c", code, where], dict(os.environ))], self.runs / t["id"], poll=0.05)
            return run
        self.assertEqual(self.go(body("/group/x", 3)), 0)
        self.assertEqual(self.leases.failure_count("sft/0"), 0)
        self.started.clear(); self.done.clear()
        self.go(body("/tmp/x", 1))              # a full disk of this node says nothing about the shared volume
        self.assertEqual(self.leases.failure_count("sft/0"), 1)

    def test_a_stop_is_not_forgotten(self):
        """Ctrl-C while the task is lost, or while the storage does not answer: the worker ends, it takes no other task."""
        def stopped(error):
            def body(t):
                with children.StopOnSignal(self.runs / t["id"]):
                    os.kill(os.getpid(), signal.SIGTERM)
                    if error:
                        raise error
            return body
        gone = OSError(errno.ESTALE, "Stale file handle")
        release = lease.Lease.release

        def cut_off(held):
            release(held)
            raise gone
        for i in range(4):
            (self.runs / f"sft/{i}").mkdir(parents=True)
        for error, broken in ((lease.LeaseLost("lost"), release), (M.Interrupted("SIGTERM"), cut_off), (None, release)):
            with self.subTest(error=error), mock.patch.object(lease.Lease, "release", broken):
                self.started.clear(); self.done.clear()
                self.assertEqual(self.go(stopped(error)), 130)
                self.assertEqual(self.started, ["sft/0"])
        self.assertEqual(list((self.runs / ".failures").glob("*")), [])
        self.done.clear()
        self.assertEqual(self.go(), 0, "the next worker is not stopped")

    def test_other_errors_still_end_the_worker(self):
        with mock.patch.object(Leases, "acquire", side_effect=PermissionError(errno.EACCES, "no")), self.assertRaises(PermissionError):
            self.go()

    def test_a_task_that_became_free_is_next(self):
        other = Leases(self.runs, code="c", worker="n2:gpucpu:pid2").acquire("sft/0")
        self.go(lambda t: other.release() if t["id"] == "sft/1" else None)
        self.assertEqual(self.started, ["sft/1", "sft/0", "sft/2", "sft/3"])

    def test_without_wait_every_task_is_tried_once(self):
        def body(t):
            if t["id"] == "sft/0":
                raise ValueError("a bug")
        self.assertEqual(self.go(body, wait=False), 0)
        self.assertEqual(sorted(self.started), [t["id"] for t in self.tasks])


class ProgressIsNotWorthTheTraining(Tmp):
    def test_children_go_on_while_progress_cannot_be_saved(self):
        left = [3]

        def poll():
            if left[0]:
                left[0] -= 1
                raise OSError(errno.ESTALE, "Stale file handle")
        code = "import time; time.sleep(1)"
        self.assertEqual(children.run([("w", [sys.executable, "-c", code], dict(os.environ))], self.tmp / "t", poll=0.05, on_poll=poll), {"w": 0})
        self.assertEqual(left, [0])

    def test_unreadable_files_are_not_hours_of_silence(self):
        """One look at a volume that does not answer sees no file at all: that says nothing about the children."""
        looks = []

        def look(folder):
            looks.append(1)
            return 0.0 if len(looks) > 3 else time.time()
        began = time.time() - 9000
        clock = iter([began])
        real = time.time
        with mock.patch.object(children, "last_sign", look), mock.patch.object(children.time, "time", lambda: next(clock, None) or real()):
            self.assertEqual(children.run([("w", [sys.executable, "-c", "import time; time.sleep(1)"], dict(os.environ))],
                                          self.tmp / "t", poll=0.05, stall=7200), {"w": 0})
        self.assertGreater(len(looks), 3)

    def test_a_stop_reaches_the_children_when_the_storage_answers_again(self):
        folder, real, left = self.tmp / "t", Path.write_text, [2]
        folder.mkdir()

        def full(path, *a, **k):
            if path.name == "STOP" and left[0]:
                left[0] -= 1
                raise OSError(errno.ENOSPC, "full")
            return real(path, *a, **k)
        code = "import os, sys, time\nwhile not os.path.exists(sys.argv[1]): time.sleep(0.05)\nsys.exit(75)"
        timer = threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGTERM))
        with mock.patch.object(Path, "write_text", full), children.StopOnSignal(folder), self.assertRaises(M.Interrupted):
            timer.start()
            children.run([("w", [sys.executable, "-c", code, folder / "STOP"], dict(os.environ))], folder, poll=0.05)


class CauseOfAFailure(Tmp):
    LOG = ("[rank2]: Traceback (most recent call last):\n[rank2]:   File \"x.py\", line 1, in <module>\n"
           "[rank2]: ValueError: MARKED cause\n" + "torchrun summary line\n" * 400 +
           "torch.distributed.elastic.multiprocessing.errors.ChildFailedError:\n====\nRoot Cause: exitcode 1\n====\n")

    def crash(self, log):
        folder = self.runs / "sft/x"
        code = "import sys; print(sys.stdin.read() if 0 else open(sys.argv[1]).read()); sys.exit(1)"
        (self.tmp / "log").write_text(log)
        leases = Leases(self.runs, code="c")
        try:
            children.run([("torchrun", [sys.executable, "-c", code, self.tmp / "log"], dict(os.environ))], folder, poll=0.05)
        except RuntimeError:
            leases.record_failure("sft/x", M.traceback.format_exc())
            leases.record_failure("sft/x", M.traceback.format_exc())
        return leases, status.render(self.runs, {"tasks": [{"id": "sft/x", "kind": "sft", "rows": 1}]}, leases, full=True)

    def test_the_record_and_the_screen_name_the_first_error(self):
        with mock.patch.object(tasks, "changed", return_value=""):
            leases, text = self.crash(self.LOG)
        failure = read_json(self.runs / ".failures/sft~x.json")["failures"][0]
        self.assertIn("MARKED cause", failure["error"])
        self.assertEqual(failure["first"], "[rank2]: ValueError: MARKED cause")
        self.assertEqual(text.count("ValueError: MARKED cause | last: Root Cause: exitcode 1"), 3, text)   # under FAILED, and per failure

    def test_error_lines(self):
        first = lease.first_error
        self.assertEqual(first(["\x1b[36m(TaskRunner pid=12)\x1b[0m ValueError: x"]), "ValueError: x")
        self.assertEqual(first(["no error here: fine", "  ValueError: indented", "torch.OutOfMemoryError: CUDA"]), "torch.OutOfMemoryError: CUDA")
        self.assertEqual(first(["a.b.ChildFailedError:"]), "")

    def test_a_record_of_older_code_shows_its_last_line(self):
        self.assertEqual(status.reason({"error": "Traceback (most recent call last):\n  File x\nKeyError: 'q'\n"}), "KeyError: 'q'")


class StatusScreen(Tmp):
    def setUp(self):
        super().setUp()
        self.cfg = json.loads(FIXTURE.read_text())
        self.leases = Leases(self.runs, code="new")
        self.folder = self.runs / "pilot/parse"
        self.folder.mkdir(parents=True)

    def render(self):
        return status.render(self.runs, self.cfg, self.leases, full=True)

    def test_a_worker_on_a_renamed_task_is_shown(self):
        held = Leases(self.runs, code="old", worker="n07:gpu0:pid1").acquire("old/name")
        text = self.render()
        self.assertIn("RUNNING 1", text)
        self.assertIn("old/name on n07:gpu0:pid1 code old", text)
        os.utime(held.path / "owner.json", (1, 1))
        self.assertIn("RUNNING 0", self.render())

    def test_a_damaged_record_is_named_and_the_screen_is_drawn(self):
        for name, texts in (("pilot/parse/progress.json", ("null", "[1]", '"x"', "{", '{"starts": "3"}', '{"done": null}', '{"done_at_starts": 3}')),
                            (".failures/pilot~parse.json", ("null", "[1]", '{"failures": 3}', '{"failures": [1]}'))):
            for text in texts:
                with self.subTest(name=name, text=text):
                    (self.runs / name).write_text(text)
                    screen = self.render()
                    self.assertIn("LEFT 2", screen)
                    if text not in ('{"done_at_starts": 3}', '{"failures": 3}', '{"failures": [1]}'):
                        self.assertIn(name, screen)
            (self.runs / name).unlink()

    @unittest.skipIf(os.geteuid() == 0, "root reads every file")
    def test_an_unreadable_record_is_named(self):
        path = self.folder / "progress.json"
        for path in (self.folder / "progress.json", self.folder / "COMPLETE.json"):
            path.write_text("{}"); path.chmod(0)
            text = self.render()
            self.assertIn(f"{path}: cannot be read (PermissionError)", text)
            self.assertIn("LEFT 2", text)
            path.chmod(0o600); path.unlink()

    def test_a_damaged_progress_record_does_not_fail_the_task(self):
        for text in ("[1]", '{"starts": "3", "done": null, "done_at_starts": 1}'):
            (self.folder / "progress.json").write_text(text)
            tasks._start_real(self.folder, {"id": "pilot/parse"}, "c")
            self.assertEqual(read_json(self.folder / "progress.json")["starts"], 1)

    def test_sft_that_never_reaches_its_next_checkpoint_is_named(self):
        """Killed before every checkpoint: the last step in steps.jsonl differs each time, the saved step does not."""
        work, task = self.tmp, {"id": "sft/x", "kind": "sft", "name": "x", "rows": 1, "sft": {"export_fracs": [1.0]}}
        folder = self.runs / "sft/x"
        write_json(folder / "plan.json", {"total_steps": 100})
        write_json(folder / "ckpt/latest.json", {"step": 30, "files": {"a": "b"}})
        self.patch(models, "resolve", return_value=self.tmp / "hub")
        self.patch(children, "gpu_ids", return_value=["0"])
        for reached in (40, 55, 38, 41):
            def killed(folder, argv, on_poll=None, **k):
                append(folder / "steps.jsonl", [{"step": reached}])
                on_poll()
                raise KeyboardInterrupt
            with mock.patch.object(tasks, "run_torchrun", killed), self.assertRaises(KeyboardInterrupt):
                tasks.run(self.runs, task, "new")
        self.assertEqual(read_json(folder / "progress.json")["done_at_starts"][-3:], [30, 30, 30])
        self.assertIn("sft/x: 4 starts and no new rows", status.render(work / "runs", {"tasks": [task]}, self.leases))


class ChangedSettings(Tmp):
    """A finished result of other settings is neither used nor thrown away; one of older code without a hash stays valid."""

    def setUp(self):
        super().setUp()
        self.models = self.tmp / "models"
        self.by_kind = {}
        for t in study.build(CONFIG["study"]):
            self.by_kind.setdefault(t["kind"], t)
        write_json(self.tmp / "data/DONE.json", {"prompts": prompts.fingerprint()})

    def complete(self, task, result):
        write_json(self.runs / task["id"] / "COMPLETE.json", {"code": "c", "at": 1, "result": result})

    def screen(self, task):
        plan = [task if t["id"] == task["id"] else t for t in study.build(CONFIG["study"])]
        return status.render(self.runs, {"tasks": plan}, Leases(self.runs, code="c"))

    def assertKept(self, task, *words):
        before = {p: p.read_bytes() for p in self.tmp.rglob("*") if p.is_file()}
        self.assertFalse(tasks.is_done(self.runs, task))
        text = self.screen(task)
        for w in ("finished under other settings", *words):
            self.assertIn(w, text)
        for p, body in before.items():
            self.assertEqual(p.read_bytes(), body, p)

    def test_sft(self):
        t = self.by_kind["sft"]
        self.patch(models, "resolve", side_effect=AssertionError("it must refuse before it needs a model"))
        spec = {**t["sft"], "name": t["name"], "model": "/a", "data": "/b", "export_dir": "/c"}
        names = [f"sft-{t['name']}-f0.75", f"sft-{t['name']}-final"]
        for n in names:
            fixture.exported_model(self.models / n, {"run": t["name"], "spec": spec})
        folder = self.runs / t["id"]
        write_json(folder / "plan.json", {"total_steps": 1}); write_json(folder / "DONE.json", {"steps": 1})
        append(folder / "steps.jsonl", [{"step": 0}])
        old = {"exports": names, "plan": {"total_steps": 1}}
        new = {**old, "setting": checkpoints.signature(spec), "history": checkpoints.file_id(folder / "steps.jsonl")}
        for result in (old, new):
            self.complete(t, result)
            self.assertTrue(tasks.is_done(self.runs, t))
            self.assertNotIn("other settings", self.screen(t))
            other = {**t, "sft": {**t["sft"], "warmup": 0.5}}
            self.assertKept(other, f"warmup: {t['sft']['warmup']} -> 0.5")
            with self.assertRaisesRegex(RuntimeError, "other settings"):
                tasks.run(self.runs, other, "c")

    def test_grpo(self):
        t = self.by_kind["grpo"]
        total, name = t["grpo"]["expected_steps"], t["id"].split("/")[1]
        fixture.exported_model(self.models / f"grpo-{name}-u{total}", {"from": f"global_step_{total}"})
        old = {"selected_step": total, "last_step": total, "exported_steps": [total], "val_mean": {str(total): 0.5}}
        self.complete(t, old)
        self.assertTrue(tasks.is_done(self.runs, t))
        self.assertIn(f"{t['id']}: selected {total}", analysis.report(self.tmp, self.runs, {"tasks": [t], "study": CONFIG["study"]}, ""))
        shutil.rmtree(self.models)
        self.assertFalse(tasks.is_done(self.runs, t), "a result without its exports")
        self.complete(t, {**old, "setting": "other"})
        self.assertKept(t, "GRPO settings")
        with self.assertRaisesRegex(RuntimeError, "other settings"):
            tasks.run(self.runs, t, "c")

    def test_eval(self):
        t = next(t for t in study.build(CONFIG["study"]) if t["id"] == "eval/base/aime")
        b = evaluate.sampling(t)
        folder, result = self.runs / t["id"], {"base": {"samples": 2 * b["n"]}}
        append(folder / "scored/base.jsonl", [{"pid": 1}, {"pid": 2}])
        old = {"task": t, "sampling": b, "models": result, "code": "c"}
        new = {**old, "rows_per_model": 2, "grader": grader.version(), "files": {"base": checkpoints.file_id(folder / "scored/base.jsonl")}}
        self.complete(t, result)
        for summary in (old, new):
            write_json(folder / "summary.json", summary)
            self.assertTrue(tasks.is_done(self.runs, t))
            with mock.patch.dict(study.BENCHES, aime={**study.BENCHES["aime"], "max_tokens": 5}):
                self.assertKept(t, "max_tokens: 8192 -> 5")
        with mock.patch.object(grader, "version", return_value="next"):
            self.assertKept(t, "grader version")
            write_json(folder / "summary.json", old)
            self.assertTrue(tasks.is_done(self.runs, t))

    def test_scores_of_other_settings_are_kept(self):
        row = {"pid": 1, "seed": 0, "texts": ["\\boxed{1}"], "finish": ["stop"], "ntok": [3]}
        self.patch(evaluate, "complete_row", return_value=True)
        self.patch(evaluate, "grade_many", side_effect=lambda pairs, on_timeout: [True] * len(pairs))
        folder = self.runs / "eval/x"
        def score(made):
            return evaluate.score_rows(folder, "base", [{**row, "setting": made}], {1: "1"}, 1, lambda **k: None)
        score("old")
        first = (folder / "scored/base.jsonl").read_bytes()
        score("old")
        self.assertEqual(len(list((folder / "scored").iterdir())), 1)
        score("new")
        kept = [p for p in (folder / "scored").iterdir() if p.name != "base.jsonl"]
        self.assertEqual([p.read_bytes() for p in kept], [first])
        self.assertIn(b'"new"', (folder / "scored/base.jsonl").read_bytes())
        with mock.patch.object(grader, "version", return_value="next"):
            score("new")
        self.assertEqual(len(list((folder / "scored").iterdir())), 3)

    def test_prompt(self):
        t = self.by_kind["eval"]
        self.assertNotIn("prompt format", self.screen(t))
        with mock.patch.object(prompts, "INSTRUCTION", "other"):
            self.assertIn("prompt format differs", self.screen(t))

    def test_old_results_pass_the_audit_of_the_screen(self):
        ce, sft = self.by_kind["init_ce"], self.by_kind["sft"]
        out = self.tmp / "data/omi/train_init_ce.npy"
        self.complete(ce, {"rows": 1, "mean": 0.5})
        self.assertFalse(tasks.is_done(self.runs, ce))
        out.parent.mkdir(); out.write_bytes(b"x")
        self.assertTrue(tasks.is_done(self.runs, ce))
        self.complete(sft, {"exports": [], "plan": {"total_steps": 1}})
        from tailsft_rebuttal import reliability
        rows = [{"id": t["id"], "state": "DONE"} for t in (ce, sft)]
        self.assertEqual(len(list(reliability.records(self.runs, {"tasks": [ce, sft]}, rows))), 2)


class GrpoTrainedUnderOtherSettings(Tmp):
    def test_a_trained_run_without_a_result_is_not_relabelled(self):
        t = next(t for t in study.build(CONFIG["study"]) if t["kind"] == "grpo")
        name, total = t["id"].split("/")[1], t["grpo"]["expected_steps"]
        folder, model_dir = self.runs / t["id"], self.tmp / "models"
        fixture.exported_model(model_dir / f"sft-{t['init']}-final")
        fixture.exported_model(model_dir / f"grpo-{name}-u{total}", {"from": f"global_step_{total}"})
        (folder / "data").mkdir(parents=True); (folder / "data/val.parquet").touch()
        (folder / "ckpt").mkdir()
        (folder / "ckpt/latest_checkpointed_iteration.txt").write_text(str(total))
        write_json(folder / "ckpt/published.json", {"step": total, "setting": {"id": t["id"], "init": t["init"], "seed": t["seed"], "grpo": {"lr": 1}}})
        self.patch(grpo, "expected_validation", return_value=fixture.plan())
        self.patch(children, "gpu_ids", return_value=["0"])
        with self.assertRaisesRegex(RuntimeError, "settings have changed"):
            grpo.run(self.tmp, self.runs, t, "c", lambda **k: None)


class VerlTimeout(Tmp):
    def test_ranks_wait_longer_than_the_ten_minutes_of_verl(self):
        t = next(t for t in study.build(CONFIG["study"]) if t["kind"] == "grpo")
        args = grpo.overrides(t, Path("/m"), Path("/d"), Path("/r"), 8)
        self.assertEqual([a for a in args if "nccl_timeout" in a], ["actor_rollout_ref.nccl_timeout=21600"])


class HungMerger(Tmp):
    def test_it_ends_with_everything_it_started_and_keeps_the_shards(self):
        step = self.tmp / "global_step_18"
        (step / "actor").mkdir(parents=True); (step / "actor/model.pt").write_text("x")
        fake = self.tmp / "python"
        fake.write_text(f"#!/bin/sh\nsleep 60 &\necho $! > {self.tmp}/pids; echo $$ >> {self.tmp}/pids\nwait\n")
        fake.chmod(0o755)
        began = time.monotonic()
        with mock.patch.object(grpo, "MERGE_SECONDS", 1.0), self.assertRaisesRegex(children.Stalled, "merger"):
            grpo.merge(step, self.tmp / "out", py=str(fake))
        self.assertLess(time.monotonic() - began, 30)
        pids = [int(x) for x in (self.tmp / "pids").read_text().split()]
        self.assertEqual((len(pids), [p for p in pids if p in children.process_table()]), (2, []))
        self.assertTrue((step / "actor/model.pt").is_file())
        self.assertFalse((self.tmp / "out").exists())

    def test_its_output_is_in_the_error(self):
        fake = self.tmp / "python"
        fake.write_text("#!/bin/sh\necho no such shard >&2\nexit 1\n"); fake.chmod(0o755)
        with self.assertRaisesRegex(RuntimeError, "no such shard"):
            grpo.merge(self.tmp / "s", self.tmp / "out", py=str(fake))


class Downloads(Tmp):
    def setUp(self):
        super().setUp()
        (self.tmp / "lib").mkdir()
        # Stands in for the package in the child process: a mirror whose lock is held for ever, one that answers slowly.
        (self.tmp / "lib/huggingface_hub.py").write_text(
            "import os, time\nfrom pathlib import Path\n"
            "def get(repo, kw, name):\n"
            "    kind = 'datasets--' if kw.get('repo_type') == 'dataset' else 'models--'\n"
            "    folder = Path(os.environ['HF_HUB_CACHE']) / (kind + repo.replace('/', '--')); folder.mkdir(parents=True, exist_ok=True)\n"
            "    Path(os.environ['HF_HUB_CACHE'], 'pid').write_text(str(os.getpid()))\n"
            "    while 'stuck' in kw['endpoint']: time.sleep(0.1)\n"
            "    for i in range(8):\n"
            "        with open(folder / name, 'a') as h: h.write('x')\n"
            "        time.sleep(0.25)\n"
            "    print('bar 100%', end='')\n"
            "    return folder / name if name != 'model.safetensors' else folder\n"
            "def snapshot_download(repo, **kw): return str(get(repo, kw, 'model.safetensors'))\n"
            "def hf_hub_download(repo, filename, **kw): return str(get(repo, kw, filename))\n")
        env = mock.patch.dict(os.environ, {"PYTHONPATH": str(self.tmp / "lib"), "HF_HUB_CACHE": str(self.tmp / "hub"),
                                           "TAILSFT_REBUTTAL_LOCAL_MODELS": str(self.tmp / "none"),
                                           "TAILSFT_REBUTTAL_HF_ENDPOINTS": "https://stuck https://slow"})
        env.start(); self.addCleanup(env.stop)
        self.patch(models, "DOWNLOAD_STALL", 1.5, create=True)

    def test_a_held_lock_ends_and_the_next_mirror_is_used(self):
        self.assertEqual(models.resolve("o/m", "r"), self.tmp / "hub/models--o--m")      # 2 s of slow growth is no stall
        with mock.patch.dict(data.SOURCES, x=("o/d", "r", ["f.jsonl"])):
            self.assertEqual(data.download("x"), [self.tmp / "hub/datasets--o--d/f.jsonl"])
        with mock.patch.dict(os.environ, {"TAILSFT_REBUTTAL_HF_ENDPOINTS": "https://stuck"}), self.assertRaisesRegex(RuntimeError, "no new data"):
            models.resolve("o/m", "r")
        self.assertNotIn(int((self.tmp / "hub/pid").read_text()), children.process_table())

    def test_a_lost_task_ends_the_download(self):
        with mock.patch.object(lease, "check", side_effect=lease.LeaseLost("lost")), self.assertRaises(lease.LeaseLost):
            models.resolve("o/m", "r")


class IncompleteSharedModel(Tmp):
    def test_the_next_source_is_used_and_the_folder_named_once(self):
        shared = self.tmp / "models/m"; shared.mkdir(parents=True)
        (shared / "config.json").write_text("{}")
        good = self.tmp / "good"; good.mkdir(); (good / "model.safetensors").write_text("x")
        parts = [f"model-0000{i}-of-00002.safetensors" for i in (1, 2)]
        said = self.patch(models, "print", create=True)

        def got():
            return models.resolve("o/m", "r", download=lambda *a: good)
        with mock.patch.dict(os.environ, {"TAILSFT_REBUTTAL_LOCAL_MODELS": str(self.tmp / "models")}):
            self.assertEqual(got(), good)                                   # config only
            (shared / parts[0]).write_text("x")
            self.assertEqual(got(), good)                                   # a shard, no index
            (shared / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": parts[0], "b": parts[1]}}))
            self.assertEqual((got(), got()), (good, good))                  # one of two shards
            self.assertEqual(sum(parts[1] in str(c) for c in said.call_args_list), 1)
            (shared / parts[1]).touch()
            self.assertEqual(got(), good)                                   # an empty shard
            (shared / parts[1]).write_text("x")
            self.assertEqual(got(), shared)


class Launcher(Tmp):
    def setUp(self):
        super().setUp()
        # As long as on the cluster: user, project and host names in the path of the runtime folder.
        self.repo, self.work = self.tmp / "repo", self.tmp / "gv" / ("u" * 24) / "tailsft-rebuttal"
        shutil.copytree(ROOT, self.repo, ignore=shutil.ignore_patterns("runs", "__pycache__", ".git"))
        shutil.copy(FIXTURE, self.repo / "configs/experiment.json")
        shutil.copytree(ROOT / "tests/fake_gpu/torch", self.repo / "src/torch")
        (self.tmp / "dev").mkdir(); (self.tmp / "bin").mkdir()
        smi = self.tmp / "bin/nvidia-smi"; smi.write_text("#!/bin/sh\necho 0\n"); smi.chmod(0o755)
        values = dict(GV=self.tmp / "gv", WORK=self.work, PY=sys.executable, CODE="test", NODE_LOCK=self.tmp / "node.lock", GPU_DEV=self.tmp / "dev")
        (self.repo / ".cluster_env.local.sh").write_text("".join(f"{k}={v}\n" for k, v in values.items()))
        (self.work / "logs").mkdir(parents=True)
        (self.work / ".setup.done").write_text("now test host\n")
        self.env = dict(os.environ, PATH=f"{self.tmp / 'bin'}:{os.environ['PATH']}", TAILSFT_REBUTTAL_WAIT_SECONDS="0.2")

    def sh(self, *args, shell="bash"):
        return subprocess.run([shell, str(self.repo / "scripts/run.sh"), *args], env=self.env, capture_output=True, text=True, timeout=100)

    def test_a_process_can_open_a_socket_below_tmpdir(self):
        """What a DataLoader worker does; with an 86-character TMPDIR it failed and the trainer waited for its batch for ever."""
        code = ("from multiprocessing import connection, util\n"
                "l = connection.Listener(family='AF_UNIX'); print('open'); l.close()")
        script = f'REPO="{self.repo}"; ACTION=status; . "$REPO/scripts/cluster_env.sh" 2>/dev/null; "$PY" -c "{code}"; "$PY" -c "import os; print(os.environ[\'TMPDIR\'])"'
        r = subprocess.run(["bash", "-c", script], env=self.env, capture_output=True, text=True, timeout=60)
        self.assertIn("open", r.stdout, r.stderr)
        self.assertEqual(node_check.check_socket_dir(r.stdout.split()[-1], 32, "TMPDIR"), [])

    def test_node_check_refuses_a_long_tmpdir(self):
        env = {"TAILSFT_REBUTTAL_SOCK_DIR": "/tmp/s", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}
        self.assertTrue(any("TMPDIR" in p for p in node_check.run(env={**env, "TMPDIR": "/group-volume/" + "x" * 73}, smi="")[0]))
        self.assertFalse(any("TMPDIR" in p for p in node_check.run(env={**env, "TMPDIR": "/tmp/sp-1000-1234567"}, smi="")[0]))

    def test_sh_works_like_bash(self):
        r = self.sh("status", shell="sh")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("LEFT 2", r.stdout)

    @unittest.skipIf(os.geteuid() == 0, "root writes everywhere")
    def test_status_of_a_work_folder_that_cannot_be_written(self):
        self.assertEqual(self.sh("status").returncode, 0)
        (self.repo / "runs").unlink()
        shutil.rmtree(self.work / "runtime")
        folders = [self.repo, self.work, *(p for p in self.work.rglob("*") if p.is_dir())]
        for p in folders:
            p.chmod(0o500)
        try:
            r = self.sh("status")
        finally:
            for p in folders:
                p.chmod(0o700)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("LEFT 2", r.stdout)

    def test_a_pull_does_not_reach_a_running_worker(self):
        """The first task changes the checkout (git pull on another node); the children of the next one run the old code."""
        t = self.repo / "src/tailsft_rebuttal/tasks.py"
        t.write_text(t.read_text().replace("def run_example(runs, task, code):\n", "def run_example(runs, task, code):\n"
                     "    import subprocess, sys\n"
                     f"    with open({str(self.repo / 'src/tailsft_rebuttal/passk.py')!r}, 'a') as h: h.write('\\nNEW = 1\\n')\n"
                     "    out = subprocess.run([sys.executable, '-c', 'from tailsft_rebuttal import passk; print(hasattr(passk, \"NEW\"))'],\n"
                     "                         capture_output=True, text=True, env=dict(os.environ))\n"
                     "    print('child has the new code:', out.stdout.strip(), out.stderr[-300:], flush=True)\n"))
        r = self.sh()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(r.stdout.count("child has the new code: False"), 2, r.stdout)
        kept = list((self.work / "code").iterdir())
        self.assertEqual(len(kept), 1)
        self.assertTrue(kept[0].name.startswith("test-"))
        self.assertTrue((kept[0] / "configs/olmo3_chat_template.jinja").is_file())


if __name__ == "__main__":
    unittest.main()
