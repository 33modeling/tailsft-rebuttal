"""Broken GPUs: the real run.sh, worker loop, children and GPU check; only torch and nvidia-smi are replaced (tests/fake_gpu).
A before a task, B after a failed or hung task, C what counts against the task, D a good node stays in use, E nothing left behind."""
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
from tailsft_rebuttal import __main__ as M  # noqa: E402
from tailsft_rebuttal import children, gpu_check, node_check, status  # noqa: E402
from tailsft_rebuttal import lease as L  # noqa: E402
from tailsft_rebuttal.lease import Leases  # noqa: E402
from tailsft_rebuttal.resume import Interrupted, read_json  # noqa: E402

FAKE = str(ROOT / "tests/fake_gpu")
FIXTURE = ROOT / "tests/fixtures/template_experiment.json"
SLEEP = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(100)"


def kinds(*k):
    return ",".join(f"{i}:{x}" for i, x in enumerate(k))


def alive(pid):
    return int(pid) in children.process_table()


def gone(pid, seconds=10):
    until = time.monotonic() + seconds
    while alive(pid) and time.monotonic() < until:
        time.sleep(0.1)
    return not alive(pid)


def probes(tmp):
    """Test processes of gpu_check that belong to this test (FAKE_GPU_DIR in their environment)."""
    out = []
    for pid in children.process_table():
        try:
            env = Path(f"/proc/{pid}/environ").read_bytes()
        except OSError:
            continue
        if b"GPUCHECK_IDLE=" in env and f"FAKE_GPU_DIR={tmp}".encode() in env:
            out.append(pid)
    return out


class Tmp(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(t.cleanup)
        self.tmp = Path(t.name)


class RunSh(Tmp):
    def setUp(self):
        super().setUp()
        self.repo, self.work, self.dev = self.tmp / "repo", self.tmp / "gv/work", self.tmp / "dev"
        shutil.copytree(ROOT, self.repo, ignore=shutil.ignore_patterns("runs", "__pycache__", ".git"))
        shutil.copy(FIXTURE, self.repo / "configs/experiment.json")
        shutil.copytree(ROOT / "tests/fake_gpu/torch", self.repo / "src/torch")   # cluster_env.sh sets PYTHONPATH to src
        self.lock = self.tmp / "node.lock"
        values = dict(GV=self.tmp / "gv", WORK=self.work, PY=sys.executable, CODE="test", NODE_LOCK=self.lock, GPU_DEV=self.dev)
        (self.repo / ".cluster_env.local.sh").write_text("".join(f"{k}={v}\n" for k, v in values.items()))
        (self.work / "logs").mkdir(parents=True)
        (self.work / ".setup.done").write_text("now test host\n")
        self.dev.mkdir()
        (self.tmp / "bin").mkdir()

    def smi(self, body):
        f = self.tmp / "bin/nvidia-smi"
        f.write_text(f"#!/bin/sh\n{body}\n")
        f.chmod(0o755)

    def env(self, *k, **extra):
        e = {x: v for x, v in os.environ.items() if x not in ("CUDA_VISIBLE_DEVICES", children.NODE_GPUS)}
        return dict(e, PATH=f"{self.tmp / 'bin'}:{os.environ['PATH']}", FAKE_GPU=kinds(*k), FAKE_GPU_DIR=str(self.tmp),
                    GPU_CHECK_SECONDS="2", GPU_CHECK_AGAIN="0", TAILSFT_REBUTTAL_WAIT_SECONDS="0.2", **extra)

    def go(self, *k, listed=None, **extra):
        if listed is not False:
            self.smi("printf '%s'" % "".join(f"{i}\\n" for i in range(len(k) if listed is None else listed)))
        return subprocess.run(["bash", str(self.repo / "scripts/run.sh")], env=self.env(*k, **extra), stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, timeout=100)

    def assertRefused(self, r):
        self.assertEqual(r.returncode, 5, r.stdout)
        self.assertIn("NODE BROKEN", r.stdout)
        self.assertNotIn("worker started", r.stdout)
        for folder in (".failures", ".leases"):
            self.assertEqual(list((self.work / "runs" / folder).glob("*")), [])
        self.assertFalse((self.work / "runs/pilot").exists())
        self.assertEqual(probes(self.tmp), [])

    def test_good_node_finishes_the_queue(self):
        r = self.go("ok", "ok", "ok")
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("all GPUs: 0 1 2)", r.stdout)
        self.assertIn("tasks done 2/2", r.stdout)

    def test_any_broken_gpu_or_link_refuses_the_whole_node(self):
        for bad in ("hang", "ecc", "lost", "wrong", "crash", "nolink", "linkhang", "held", "full", "weak"):   # full, held: another program
            with self.subTest(bad):
                r = self.go("ok", bad, "ok")
                self.assertRefused(r)
                self.assertIn("GPU 1", r.stdout)
        self.assertEqual(self.go("ok", "ok", "ok").returncode, 0)     # the next, good node

    def test_a_good_node_is_not_refused_for_another_reason(self):
        for k in ("noimport", "once-ecc", "once-hang"):
            with self.subTest(k):
                for f in self.tmp.glob("seen-*"):
                    f.unlink()
                shutil.rmtree(self.work / "runs", ignore_errors=True)
                r = self.go("ok", k, "ok")
                self.assertEqual(r.returncode, 0, r.stdout)

    def test_failure_of_the_check_itself_does_not_stop_the_node(self):
        real = self.repo / "src/tailsft_rebuttal/gpu_check.py"
        real.write_text(real.read_text().replace("    result = check(ids, idle=a.idle", "    raise OSError('no space')\n    result = check(ids, idle=a.idle"))
        r = self.go("ok", "ok")
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertIn("the GPU check itself failed", r.stdout)

    def test_gpu_missing_from_nvidia_smi_is_noticed_by_its_device_file(self):
        for i in range(3):
            (self.dev / f"nvidia{i}").touch()
        r = self.go("ok", "ok", "lost", listed=2)
        self.assertRefused(r)
        self.assertIn("GPU 2", r.stdout)
        if os.getuid():                       # a file this container may not open belongs to somebody else's GPU
            (self.dev / "nvidia2").chmod(0)
            self.assertEqual(self.go("ok", "ok", "lost", listed=2).returncode, 0)

    def test_hanging_or_failing_nvidia_smi(self):
        gc = self.repo / "src/tailsft_rebuttal/gpu_check.py"
        gc.write_text(gc.read_text().replace("def smi_ids(seconds=60.0)", "def smi_ids(seconds=1.0)")
                      .replace('Path("/dev")', f'Path("{self.dev}")'))
        nc = self.repo / "src/tailsft_rebuttal/node_check.py"
        nc.write_text(nc.read_text().replace("def smi_text(seconds=30)", "def smi_text(seconds=1)"))
        for i in (4, 5):                      # device numbers of a container need not start at 0; CUDA counts from 0
            (self.dev / f"nvidia{i}").touch()
        for body in ("trap '' TERM; sleep 90", "exit 9"):
            for k, code in ((("ok", "ok"), 0), (("ok", "hang"), 5)):
                with self.subTest(body=body, k=k):
                    self.smi(body)
                    began = time.monotonic()
                    r = self.go(*k, listed=False)
                    self.assertEqual(r.returncode, code, r.stdout)
                    self.assertLess(time.monotonic() - began, 40)

    def test_no_gpu(self):
        gc = self.repo / "src/tailsft_rebuttal/gpu_check.py"
        gc.write_text(gc.read_text().replace('Path("/dev")', f'Path("{self.dev}")'))
        r = self.go(listed=0)
        self.assertEqual(r.returncode, 2, r.stdout)
        self.assertIn("no GPU found", r.stdout)

    def test_closed_terminal_during_the_check_leaves_no_test_process(self):
        self.smi("printf '0\\n1\\n'")
        p = subprocess.Popen(["bash", str(self.repo / "scripts/run.sh")], env=self.env("stubborn", "stubborn"),
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
                             preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_DFL))   # the test run may ignore it
        self.addCleanup(lambda: (p.kill(), p.wait()))
        until = time.monotonic() + 30
        while len(probes(self.tmp)) < 2 and time.monotonic() < until:
            time.sleep(0.02)
        time.sleep(0.5)
        self.assertEqual(len(probes(self.tmp)), 2)
        os.killpg(p.pid, signal.SIGHUP)
        p.wait(20)
        until = time.monotonic() + 20
        while probes(self.tmp) and time.monotonic() < until:
            time.sleep(0.2)
        time.sleep(1)                         # between the first and the second try
        while probes(self.tmp) and time.monotonic() < until:
            time.sleep(0.2)
        self.assertEqual(probes(self.tmp), [])

    def test_stopped_launcher_during_the_check_leaves_no_test_process(self):
        """The signal reaches run.sh alone, not the check it started."""
        self.smi("printf '0\\n1\\n'")
        for s in (signal.SIGTERM, signal.SIGINT):
            with self.subTest(s):
                p = subprocess.Popen(["bash", str(self.repo / "scripts/run.sh")], env={**self.env("stubborn", "stubborn"), "GPU_CHECK_SECONDS": "40"},
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
                                     preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL))
                self.addCleanup(lambda p=p: (p.kill(), p.wait(), p.stdout.close()))
                until = time.monotonic() + 30
                while len(probes(self.tmp)) < 2 and time.monotonic() < until:
                    time.sleep(0.05)
                self.assertEqual(len(probes(self.tmp)), 2)
                p.send_signal(s)
                self.assertEqual(p.wait(20), 130)
                self.assertTrue(all(gone(pid, 5) for pid in probes(self.tmp)))
                self.assertEqual(list((self.work / "runs/.leases").glob("*")), [])

    def test_gpus_held_by_a_worker_started_meanwhile(self):
        """Two run.sh at the same moment: the second one's check finds the GPUs busy and follows the first one's worker."""
        self.smi("printf '0\\n1\\n'")
        p = subprocess.Popen(["bash", str(self.repo / "scripts/run.sh")], env=self.env("ok", "hang"), stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True)
        self.addCleanup(lambda: (p.kill(), p.wait(), p.stdout.close()))
        for line in p.stdout:
            if "checking GPU" in line:
                break
        log = self.tmp / "first.log"
        log.touch()
        first = subprocess.Popen([sys.executable, "-c", "import time\nfrom tailsft_rebuttal import node_lock\n"
                                  "assert node_lock.take()\ntime.sleep(7)"],
                                 env=dict(os.environ, PYTHONPATH=str(ROOT / "src"), TAILSFT_REBUTTAL_NODE_LOCK=str(self.lock),
                                          TAILSFT_REBUTTAL_WORKER_LOG=str(log)))
        threading.Thread(target=first.wait, daemon=True).start()
        out = p.stdout.read()
        self.assertEqual(p.wait(60), M.INCOMPLETE, out)
        self.assertIn("a worker already runs on this node", out)
        self.assertNotIn("NODE BROKEN", out)

    def test_processes_of_a_killed_worker_are_ended_first(self):
        held = lambda queue: subprocess.Popen([sys.executable, "-c", SLEEP], start_new_session=True,
                                              env=dict(os.environ, TAILSFT_REBUTTAL_LEASE=f"{queue}/runs/.leases/sft~x|token"))
        mine, other = held(self.work), held(self.tmp / "gv/other")
        for p in (mine, other):
            self.addCleanup(lambda p=p: (p.kill(), p.wait()))
        r = self.go("ok", "ok")
        self.assertEqual(r.returncode, 0, r.stdout)
        self.assertEqual(mine.wait(5), -signal.SIGKILL)
        self.assertIsNone(other.poll())

    def test_a_worker_that_meets_a_broken_gpu_ends_run_sh_with_5(self):
        """The real loop in the real worker process: the GPU breaks after the check, during the first task."""
        t = self.repo / "src/tailsft_rebuttal/tasks.py"
        t.write_text(t.read_text().replace("def run_example(runs, task, code):\n", "def run_example(runs, task, code):\n"
                                           "    os.environ['FAKE_GPU'] = '0:ok,1:ecc'\n    raise RuntimeError('torchrun exited 1')\n"))
        r = self.go("ok", "ok")
        self.assertEqual(r.returncode, 5, r.stdout)
        self.assertIn("NODE STOPPED", r.stdout)
        self.assertIn("NODE BROKEN", r.stdout)
        rec = read_json(self.work / "runs/.failures/pilot~parse.json")
        self.assertEqual(len(rec["failures"]), 1)
        self.assertIn("ECC", rec["failures"][0]["node_fault"])
        self.assertEqual(list((self.work / "runs/.leases").glob("*")), [])


class WorkerLoop(Tmp):
    """M.worker with a task that starts real child processes (children.run)."""

    def setUp(self):
        super().setUp()
        self.runs = self.tmp / "runs"
        self.tasks = [{"id": f"sft/{i}", "kind": "sft", "after": []} for i in range(4)]
        self.started, self.done = [], set()
        for p in (mock.patch.dict(os.environ, {"PYTHONPATH": f"{FAKE}:{ROOT / 'src'}", "FAKE_GPU_DIR": str(self.tmp),
                                               "FAKE_GPU": "", children.NODE_GPUS: "0,1,2", "TAILSFT_REBUTTAL_WAIT_SECONDS": "0.05"}),
                  mock.patch.object(gpu_check, "GPU_SECONDS", 2.0), mock.patch.object(gpu_check, "AGAIN_AFTER", 0.0),
                  mock.patch.object(M.T, "is_done", lambda runs, t: t["id"] in self.done)):
            p.start()
            self.addCleanup(p.stop)

    def go(self, host, code, *k, fails=lambda t: True, stall=None, breaks=True):
        """k: how the GPUs behave from the moment the task runs."""
        def run(runs, t, c):
            self.started.append((host, t["id"]))
            if fails(t):
                os.environ["FAKE_GPU"] = kinds(*k)
                (runs / t["id"]).mkdir(parents=True, exist_ok=True)
                with children.StopOnSignal(runs / t["id"]):
                    children.run([(f"rank-{g}", [sys.executable, "-uc", code], dict(os.environ)) for g in children.gpu_ids()],
                                 runs / t["id"], poll=0.1, stall=stall)
            self.done.add(t["id"])
        os.environ["FAKE_GPU"] = ""
        with mock.patch.object(M.T, "run", run):
            return M.worker(self.runs, {"tasks": self.tasks}, Leases(self.runs, code="c", worker=f"{host}:gpucpu:pid1"), True)

    def failures(self, task="sft/0"):
        return read_json(self.runs / ".failures" / (task.replace("/", "~") + ".json"), {"failures": []})["failures"]

    def leases(self):
        return Leases(self.runs, code="c", worker="look:gpucpu:pid0")

    def test_fault_ends_the_worker_and_another_node_goes_on(self):
        for k in ("ecc", "lost", "hang", "crash", "nolink", "weak"):      # weak: fails under load only
            with self.subTest(k):
                shutil.rmtree(self.runs, ignore_errors=True); self.started.clear(); self.done.clear()
                self.assertEqual(self.go("bad", "raise SystemExit(1)", "ok", k, "ok"), 5)
                self.assertEqual(self.started, [("bad", "sft/0")], self.failures())
                self.assertIn("GPU 1", self.failures()[0]["node_fault"])
                self.assertEqual(self.leases().failure_count("sft/0"), 0)
                self.assertEqual(list((self.runs / ".leases").glob("*")), [])
                self.assertEqual(self.go("good", "", "ok"), 0)
                self.assertEqual(len(self.done), 4)

    def test_hung_task_on_a_hung_gpu(self):
        self.assertEqual(self.go("bad", SLEEP, "hang", stall=1.0), 5)
        self.assertIn("no answer", self.failures()[0]["node_fault"])
        self.assertIn("Stalled", self.failures()[0]["error"])

    def test_code_bug_is_counted_and_stops_the_task(self):
        for error in ("raise KeyError('x')", "assert False, 'device-side assert triggered'",
                      "raise RuntimeError('CUDA out of memory')"):
            with self.subTest(error):
                shutil.rmtree(self.runs, ignore_errors=True); self.started.clear(); self.done.clear()
                self.assertEqual(self.go("n1", error, "ok", fails=lambda t: t["id"] == "sft/0"), M.INCOMPLETE)
                self.assertEqual(self.started.count(("n1", "sft/0")), 2)
                self.assertEqual(self.leases().failure_count("sft/0"), 2)
                self.assertTrue(self.leases().stopped("sft/0"))
                self.assertEqual(len(self.done), 3)

    def test_what_says_nothing_about_the_gpu_is_no_node_fault(self):
        for k in ("noimport", "once-ecc", "once-hang"):
            with self.subTest(k):
                shutil.rmtree(self.runs, ignore_errors=True); self.done.clear()
                for f in self.tmp.glob("seen-*"):
                    f.unlink()
                self.go("n1", "raise SystemExit(1)", "ok", k, fails=lambda t: t["id"] == "sft/0")
                self.assertEqual([f.get("node_fault") for f in self.failures()], [None, None])

    def test_failure_of_the_check_itself_does_not_end_the_worker(self):
        with mock.patch.object(gpu_check, "check", side_effect=OSError("no space left")):
            self.go("n1", "raise SystemExit(1)", fails=lambda t: t["id"] == "sft/0")
            self.assertEqual((len(self.done), len(self.failures()), self.leases().failure_count("sft/0")), (3, 2, 2))
            self.assertIn("ECC", M.node_fault("CUDA error: uncorrectable ECC error encountered"))

    def test_faults_on_three_nodes_count(self):
        for n, count in (("a", 0), ("b", 0), ("c", 3)):
            self.assertEqual(self.go(n, "raise SystemExit(1)", "ecc", fails=lambda t: t["id"] == "sft/0"), 5)
            self.assertEqual(self.leases().failure_count("sft/0"), count)
        self.assertEqual(self.leases().restart_failed(), {"reopened": 1, "kept": 0})
        self.assertEqual(self.leases().failure_count("sft/0"), 0)

    def test_an_old_error_in_the_same_log_is_not_this_nodes(self):
        log = self.runs / "sft/0/logs/rank-0.log"
        log.parent.mkdir(parents=True)
        log.write_text("RuntimeError: CUDA error: uncorrectable ECC error encountered\n")   # a try on another node
        self.go("n1", "raise SystemExit(1)", fails=lambda t: t["id"] == "sft/0")
        self.assertEqual([f.get("node_fault") for f in self.failures()], [None, None])
        shutil.rmtree(self.runs); self.done.clear()
        self.assertEqual(self.go("n2", "raise RuntimeError('CUDA error: uncorrectable ECC error encountered')"), 5)

    def test_processes_that_survive_sigkill_end_the_worker(self):
        with mock.patch.object(children, "stuck", lambda: [4242]):
            self.assertEqual(self.go("n1", "raise SystemExit(1)"), 5)
        self.assertIn("4242", self.failures()[0]["node_fault"])

    def test_full_status_names_the_node_fault(self):
        self.go("bad", "raise SystemExit(1)", "ecc")
        text = status.render(self.runs, {"tasks": self.tasks}, self.leases(), full=True)
        self.assertIn("NODE FAULT, not the task's", text)
        self.assertIn("FAILED 0", text)

    def test_stop_during_the_check(self):
        """A stop while a hanging GPU is tested: the test processes end, the lease is free, nothing is counted."""
        for s in (signal.SIGTERM, signal.SIGUSR1):          # USR1: the scheduler's warning before the end of the job
            with self.subTest(s):
                shutil.rmtree(self.runs, ignore_errors=True)
                self.stop_during_the_check(s)

    def stop_during_the_check(self, signum):
        def term():
            until = time.monotonic() + 30
            while len(probes(self.tmp)) < 3 and time.monotonic() < until:
                time.sleep(0.05)
            seen.extend(probes(self.tmp))
            os.kill(os.getpid(), signum)
        seen = []
        guard = signal.signal(signum, lambda *a: None)       # a late signal must not end the test run
        self.addCleanup(signal.signal, signum, guard)
        with mock.patch.object(gpu_check, "GPU_SECONDS", 60.0):
            threading.Thread(target=term, daemon=True).start()
            began = time.monotonic()
            self.assertEqual(self.go("n1", "raise SystemExit(1)", "hang", "hang", "hang"), 130)
            self.assertLess(time.monotonic() - began, 40)
        self.assertEqual(len(seen), 3)
        self.assertEqual(probes(self.tmp), [])
        self.assertEqual(self.failures(), [])
        self.assertEqual(list((self.runs / ".leases").glob("*")), [])

    def test_stop_while_a_failed_task_is_ended(self):
        """A rank has failed, the others still save: a stop now ends the worker, it does not start the next task."""
        def term():
            until = time.monotonic() + 30
            while not children.should_stop(self.runs / "sft/0") and time.monotonic() < until:
                time.sleep(0.02)
            os.kill(os.getpid(), signal.SIGTERM)
        guard = signal.signal(signal.SIGTERM, lambda *a: None)
        self.addCleanup(signal.signal, signal.SIGTERM, guard)
        threading.Thread(target=term, daemon=True).start()
        code = "import os, time\nif os.environ['CUDA_VISIBLE_DEVICES'] == '1': raise SystemExit(1)\ntime.sleep(3)"
        with mock.patch.object(children, "gpu_ids", lambda: ["0", "1"]):
            real = children.run
            each = lambda jobs, *a, **k: real([(n, argv, dict(env, CUDA_VISIBLE_DEVICES=str(i))) for i, (n, argv, env) in enumerate(jobs)], *a, **k)
            with mock.patch.object(children, "run", each):
                self.assertEqual(self.go("n1", code), 130)
        self.assertEqual(self.started, [("n1", "sft/0")])
        self.assertEqual(self.failures(), [])
        self.assertEqual(list((self.runs / ".leases").glob("*")), [])


class Children(Tmp):
    def test_gpu_list_is_the_one_seen_at_start(self):
        smi = self.tmp / "nvidia-smi"
        smi.write_text("#!/bin/sh\nprintf '0\\n1\\n2\\n'\n"); smi.chmod(0o755)
        clean = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", children.NODE_GPUS)}
        env = {**clean, "PATH": f"{self.tmp}:{os.environ['PATH']}"}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertEqual(children.gpu_ids(), ["0", "1", "2"])
            self.addCleanup(os.environ.pop, children.NODE_GPUS, None)

            def lost(runs, t, code):
                smi.write_text("#!/bin/sh\nprintf '0\\n1\\n'\n")
                got.append(children.gpu_ids())
            got = []
            with mock.patch.object(M.T, "run", lost), mock.patch.object(M.T, "is_done", lambda r, t: False):
                M.main(["--work", str(self.tmp / "w"), "--config", str(FIXTURE), "worker"])
            self.assertEqual(got[0], ["0", "1", "2"])
            os.environ.update({children.NODE_GPUS: "", "CUDA_VISIBLE_DEVICES": "-1"})
            self.assertEqual(children.gpu_ids(), [])

    def test_ranks_of_a_killed_torchrun_end(self):
        """The launcher dies first (out of memory): its ranks, in sessions of their own, are nobody's children any more."""
        pids = self.tmp / "pids"
        code = ("import os, signal, subprocess, sys, time\n"
                f"ps = [subprocess.Popen([sys.executable, '-c', {SLEEP!r}], start_new_session=True) for _ in range(2)]\n"
                f"open({str(pids)!r}, 'w').write(' '.join(str(p.pid) for p in ps)); time.sleep(1.5); os.kill(os.getpid(), 9)")
        with self.assertRaisesRegex(RuntimeError, "exited -9"):
            children.run([("torchrun", [sys.executable, "-c", code], dict(os.environ))], self.tmp / "t", poll=0.1)
        for pid in pids.read_text().split():
            self.assertTrue(gone(pid, 1), pid)

    def test_a_process_that_a_dead_child_started_between_two_looks_ends(self):
        pid = self.tmp / "pid"
        code = ("import subprocess, sys, time\ntime.sleep(1)\n"
                f"p = subprocess.Popen([sys.executable, '-c', {SLEEP!r}], start_new_session=True)\n"
                f"open({str(pid)!r}, 'w').write(str(p.pid)); import os; os._exit(1)")
        lease = Leases(self.tmp / "runs", code="c", worker="n:gpucpu:pid1").acquire("sft/x")
        L.set_current(lease)
        self.addCleanup(lambda: (L.set_current(None), lease.release()))
        with self.assertRaisesRegex(RuntimeError, "exited 1"):
            children.run([("gen", [sys.executable, "-c", code], dict(os.environ))], self.tmp / "t", poll=3)
        left = int(pid.read_text())
        self.addCleanup(lambda: alive(left) and os.kill(left, signal.SIGKILL))
        self.assertTrue(gone(left, 1))

    def test_unreadable_environment_of_a_stuck_process_does_not_hold_the_worker(self):
        p = subprocess.Popen([sys.executable, "-c", SLEEP], env=dict(os.environ, TAILSFT_REBUTTAL_LEASE="/q/.leases/a|t"))
        self.addCleanup(lambda: (p.kill(), p.wait()))
        time.sleep(0.5)
        real, first = Path.read_bytes, []

        def read(path):
            if path.name == "environ" and not first:
                first.append(path)
                time.sleep(20)
            return real(path)
        with mock.patch.object(Path, "read_bytes", read), mock.patch.object(children, "READ_WAIT", 1.0):
            began = time.monotonic()
            self.assertIn(p.pid, children.marked("/q/.leases/"))
            self.assertLess(time.monotonic() - began, 10)

    def test_a_process_name_that_is_not_utf8(self):
        """The kernel cuts names to 15 bytes, also inside a character. Any process of the node can have such a name."""
        p = subprocess.Popen([sys.executable, "-c", "import ctypes, time; ctypes.CDLL(None).prctl(15, b'x\\xea\\xb0'); "
                              "print(1, flush=True); time.sleep(60)"], stdout=subprocess.PIPE)
        self.addCleanup(lambda: (p.kill(), p.wait(), p.stdout.close()))
        p.stdout.readline()
        self.assertIn(p.pid, children.process_table())

    def test_children_already_started_end_when_the_next_cannot_start(self):
        started, real = [], subprocess.Popen

        def second_fails(*a, **k):
            if started:
                raise OSError("Cannot allocate memory")
            started.append(real(*a, **k))
            return started[0]
        jobs = [(f"gen-{i}", [sys.executable, "-c", SLEEP], dict(os.environ)) for i in range(2)]
        with mock.patch.object(children.subprocess, "Popen", second_fails), self.assertRaises(OSError):
            children.run(jobs, self.tmp / "t", poll=0.1)
        self.addCleanup(lambda: (started[0].kill(), started[0].wait()))
        self.assertIsNotNone(started[0].poll())

    def test_a_child_that_survives_sigkill_does_not_hold_the_worker(self):
        for stop, error in ((None, children.Stalled), ("SIGTERM", Interrupted)):
            with self.subTest(stop):
                folder = self.tmp / f"t{stop}"
                real = children.kill_tree
                calls = []

                def stubborn(p):                      # the first SIGKILL has no effect
                    calls.append(p.pid)
                    return [p.pid] if len(calls) == 1 else real(p)

                jobs = [("a", [sys.executable, "-c", SLEEP], dict(os.environ))]
                if stop:
                    threading.Timer(0.5, lambda: children.stop_file(folder).write_text(stop)).start()
                else:
                    jobs.append(("b", [sys.executable, "-c", "raise SystemExit(1)"], dict(os.environ)))
                with mock.patch.object(children, "kill_tree", stubborn), self.assertRaises(error):
                    children.run(jobs, folder, poll=0.1, grace=0.5)
                self.assertTrue(gone(calls[0]))

    def test_node_check_with_a_hanging_nvidia_smi(self):
        smi = self.tmp / "nvidia-smi"
        smi.write_text("#!/bin/sh\ntrap '' TERM\nsleep 60\n"); smi.chmod(0o755)
        with mock.patch.dict(os.environ, {"PATH": f"{self.tmp}:{os.environ['PATH']}"}):
            began = time.monotonic()
            self.assertEqual(node_check.smi_text(seconds=1), "")
            self.assertLess(time.monotonic() - began, 10)


if __name__ == "__main__":
    unittest.main()
