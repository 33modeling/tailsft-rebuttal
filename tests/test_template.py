"""이 PC(CPU)에서 도는 시험. 모델을 받지 않는다(POLICY 점검표 12). GPU 노드에서 돌리지 않는다.
- 중간에 kill 한 뒤 재개한 결과 = 한 번에 돈 결과 (R1)
- 사용자가 칠 실제 명령: bash scripts/run.sh status·report, 잘못된 인자, WORK 위치 거부, runs/ 진짜 폴더 거부 (R3·R7)
- 조기 중단 gate (R2), lease·실패 예산 (R4·R5), status 의 움직이는 숫자·재시작 경고 (R6)
- import 폐포: src/ 만 빈 폴더에 복사해 다른 cwd 에서 모든 모듈 import (R8)
"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tailsft_rebuttal import gate, status, tasks  # noqa: E402
from tailsft_rebuttal.lease import Leases  # noqa: E402
from tailsft_rebuttal.resume import append, read_lines  # noqa: E402

P = "TAILSFT_REBUTTAL"
FIXTURE = ROOT / "tests/fixtures/template_experiment.json"   # the template's example tasks (CPU)


def env(work, **extra):
    e = dict(os.environ, PYTHONPATH=str(ROOT / "src"), **{f"{P}_WORK": str(work), f"{P}_CODE": "test", f"{P}_WAIT_SECONDS": "0.2"})
    e.update(extra)
    return e


def worker(work, **extra):
    return subprocess.Popen([sys.executable, "-m", "tailsft_rebuttal", "--work", str(work), "--config", str(FIXTURE), "worker", "--wait"],
                            env=env(work, **extra), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.work = self.tmp / "gv" / "work"
        self.work.mkdir(parents=True)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)


class ResumeTest(Base):
    def results(self, work, tid):
        rows = read_lines(work / "runs" / tid / "results.jsonl")
        self.assertEqual(len(rows), len({r["i"] for r in rows}), "같은 행이 두 번 저장됨")
        return sorted(json.dumps(r, sort_keys=True) for r in rows)

    def test_resume_equals_uninterrupted(self):
        whole = self.tmp / "gv" / "whole"
        p = worker(whole); p.wait(60)
        self.assertEqual(p.returncode, 0)
        self.assertTrue((whole / "runs/main/example/COMPLETE.json").is_file())
        # 같은 일을 중간에 두 번 SIGTERM 으로 끊고 다시 시작
        for _ in range(2):
            p = worker(self.work, **{f"{P}_STEP_SLEEP": "0.01", f"{P}_SAVE_SECONDS": "0"})
            time.sleep(1.2)
            p.send_signal(signal.SIGTERM)
            p.wait(30); p.stdout.close()
        p = worker(self.work); out = p.communicate(timeout=60)[0]
        self.assertEqual(p.returncode, 0, out)
        for tid in ("pilot/parse", "main/example"):
            self.assertEqual(self.results(self.work, tid), self.results(whole, tid))
        prog = json.loads((self.work / "runs/pilot/parse/progress.json").read_text())
        self.assertGreaterEqual(prog["starts"], 2)
        self.assertFalse(list((self.work / "runs/.failures").glob("*.json")), "멈춤 신호가 실패로 세어짐")

    def test_torn_line_is_dropped_and_repaired(self):
        f = self.tmp / "r.jsonl"
        f.write_text('{"i": 0}\n{"i": 1')
        self.assertEqual(read_lines(f), [{"i": 0}])
        append(f, [{"i": 2}])
        self.assertEqual(read_lines(f), [{"i": 0}, {"i": 2}])


class CliTest(Base):
    def setUp(self):
        super().setUp()
        self.repo = self.tmp / "repo"
        shutil.copytree(ROOT, self.repo, ignore=shutil.ignore_patterns("runs", "__pycache__", ".git"))
        self.local(GV=self.tmp / "gv", WORK=self.work, PY=sys.executable, ALLOW_ANY_WORK=0, CODE="test")

    def local(self, **values):
        (self.repo / ".cluster_env.local.sh").write_text("".join(f"{k}={v}\n" for k, v in values.items()))

    def run_sh(self, *args, **extra):
        e = dict(os.environ, **extra)
        return subprocess.run(["bash", str(self.repo / "scripts/run.sh"), *args], env=e,
                              capture_output=True, text=True, timeout=60, cwd=self.tmp)

    def test_status_report_retry_on_empty_work(self):
        r = self.run_sh("status")
        self.assertEqual(r.returncode, 0, r.stderr)
        n = len(tasks.load_config(ROOT / "configs/experiment.json")["tasks"])
        self.assertIn(f"LEFT {n}", r.stdout)
        self.assertTrue(r.stdout.strip().endswith("+"), "summary box must be last")
        self.assertTrue(all(ord(c) < 128 for c in r.stdout), "status must be ASCII")
        self.assertEqual(self.run_sh("status", "--full").returncode, 0)
        r = self.run_sh("report")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(Path(r.stdout.strip()).is_file())

    def test_report_is_text_only(self):
        """R17: the cluster never writes LaTeX; the report is one .txt and .tex tables are made on the PC."""
        work = self.tmp / "gv" / "work"
        r = subprocess.run([sys.executable, "-m", "tailsft_rebuttal", "--work", str(work), "report", "--out", str(self.tmp / "r.tex")],
                           capture_output=True, text=True, env=env(work), cwd=self.tmp)
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertFalse((self.tmp / "r.tex").exists())
        r = self.run_sh("report")
        self.assertTrue(r.stdout.strip().endswith(".txt"), r.stdout)
        self.assertNotIn("\\begin{tabular}", Path(r.stdout.strip()).read_text())

    def test_wrong_words_are_refused(self):
        for args in (["v4"], ["all", "v4"], ["bogus"], ["retry-failed"]):
            self.assertEqual(self.run_sh(*args).returncode, 2, args)

    def test_work_outside_group_volume_is_refused(self):
        self.local(GV=self.tmp / "elsewhere", WORK=self.work, PY=sys.executable, CODE="test")
        r = self.run_sh("status")
        self.assertEqual(r.returncode, 2)
        self.assertIn("refusing", r.stderr)

    def test_stale_shell_variables_do_not_move_paths(self):
        r = self.run_sh("status", WORK="/stale/path", PY="/stale/python", TAILSFT_REBUTTAL_WORK="/stale/w", GV="/stale")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn(f"WORK={self.work}", r.stderr)
        self.assertIn(f"PY={sys.executable}", r.stderr)

    def test_socket_dir_is_short_and_threads_are_set(self):
        r = self.run_sh("status")
        sock = re.search(r"SOCK=(\S+)", r.stderr).group(1)
        self.assertLess(len(sock) + 48, 108)
        self.assertIn(f"TMPDIR={sock}", r.stderr)     # a DataLoader worker opens a socket below TMPDIR

    def test_real_runs_directory_is_refused(self):
        (self.repo / "runs").mkdir()
        r = self.run_sh("status")
        self.assertEqual(r.returncode, 2)
        self.assertIn("real directory", r.stderr)

    def test_module_help(self):
        r = subprocess.run([sys.executable, "-m", "tailsft_rebuttal", "--help"], env=env(self.work), capture_output=True, text=True)
        self.assertEqual(r.returncode, 0)


class NodeCheckTest(unittest.TestCase):
    def test_driver_and_builds(self):
        from tailsft_rebuttal import node_check as N
        self.assertEqual(N.driver_cuda("| NVIDIA-SMI 535.1  Driver Version: 535.1  CUDA Version: 12.2 |"), (12, 2))
        self.assertEqual(N.build_cuda("2.7.1+cu126"), (12, 6))
        self.assertTrue(N.check_cuda((12, 2), (13, 0), {}))
        self.assertFalse(N.check_cuda((13, 0), (12, 6), {"torch": (12, 6), "torchvision": (12, 6)}))
        self.assertIn("mixed", N.check_cuda((13, 0), (12, 6), {"torch": (12, 6), "torchaudio": (12, 8)})[0])
        self.assertTrue(N.check_socket_dir("/group-volume/" + "x" * 80))
        self.assertFalse(N.check_socket_dir("/tmp/sp-1000-12345"))
        self.assertTrue(N.check_threads({}))
        problems, notes, driver = N.run(config=None, env={"TAILSFT_REBUTTAL_SOCK_DIR": "/tmp/s", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}, smi="")
        self.assertEqual(problems, [])

    def test_heavy_import_fails_at_start(self):
        from tailsft_rebuttal import node_check as N
        tmp = Path(tempfile.mkdtemp())
        try:
            (tmp / "c.json").write_text(json.dumps({"heavy_imports": ["no_such_heavy_lib_xyz"]}))
            problems, _, _ = N.run(config=tmp / "c.json", env={"TAILSFT_REBUTTAL_SOCK_DIR": "/tmp/s", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}, smi="")
            self.assertTrue(any("heavy import" in p for p in problems))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class SmokeAndModelsTest(Base):
    def test_smoke_runs_are_kept_apart(self):
        r = subprocess.run([sys.executable, "-m", "tailsft_rebuttal", "--work", str(self.work), "worker", "--wait", "--limit", "5"],
                           env=env(self.work), capture_output=True, text=True, timeout=60)
        self.assertNotEqual(r.returncode, 0, "real tasks cannot be run as smoke")
        self.assertIn("--limit is for the template example tasks only", r.stdout + r.stderr)
        r = subprocess.run([sys.executable, "-m", "tailsft_rebuttal", "--work", str(self.work), "--config", str(FIXTURE), "worker", "--wait", "--limit", "5"],
                           env=env(self.work), capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue((self.work / "runs-smoke/SMOKE.json").is_file())
        self.assertFalse((self.work / "runs/pilot").exists())
        (self.work / "runs").mkdir(exist_ok=True); (self.work / "runs/SMOKE.json").write_text("{}")
        r = subprocess.run([sys.executable, "-m", "tailsft_rebuttal", "--work", str(self.work), "report", "--out", str(self.tmp / "r.txt")],
                           env=env(self.work), capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)

    def test_shared_model_found_case_insensitively_without_download(self):
        from tailsft_rebuttal import models
        root = self.tmp / "models"; (root / "Qwen2.5-7B-Instruct").mkdir(parents=True)
        (root / "Qwen2.5-7B-Instruct/config.json").write_text("{}")
        (root / "Qwen2.5-7B-Instruct/model.safetensors").write_text("x")
        os.environ["TAILSFT_REBUTTAL_LOCAL_MODELS"] = str(root)
        try:
            def no_download(*a):
                raise AssertionError("must not download")
            self.assertEqual(models.resolve("qwen/qwen2.5-7b-instruct", download=no_download).name, "Qwen2.5-7B-Instruct")
        finally:
            del os.environ["TAILSFT_REBUTTAL_LOCAL_MODELS"]


class GateTest(unittest.TestCase):
    def test_wilson_and_early_stop(self):
        self.assertAlmostEqual(gate.wilson_upper(56, 200), 0.346, places=2)
        bad = [{"ok": i % 100 < 28, "reason": "format: x"} for i in range(200)]
        self.assertIn("stopped early", gate.early_stop(bad, 0.5))
        self.assertIsNone(gate.early_stop(bad[:99], 0.5))
        good = [{"ok": i % 10 < 6, "reason": ""} for i in range(200)]
        self.assertIsNone(gate.early_stop(good, 0.5))

    def test_pilot_stops_queue_early(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            cfg = json.loads(FIXTURE.read_text())
            cfg["tasks"][0]["pass_rate"] = 0.2
            c = tmp / "cfg.json"; c.write_text(json.dumps(cfg))
            work = tmp / "w"
            r = subprocess.run([sys.executable, "-m", "tailsft_rebuttal", "--work", str(work), "--config", str(c), "worker", "--wait"],
                               env=env(work), capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 4, r.stdout + r.stderr)
            self.assertIn("INCOMPLETE: 2/2", r.stderr)
            rows = read_lines(work / "runs/pilot/parse/results.jsonl")
            self.assertLess(len(rows), 200, "gate must stop before all rows")
            self.assertFalse((work / "runs/main/example/results.jsonl").exists(), "main must not start after a failed pilot")
            self.assertIn("raw", rows[0])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class LeaseStatusTest(Base):
    def test_lease_and_failure_budget_per_code(self):
        a = Leases(self.work / "runs", code="c1", worker="h:gpu0:pid1")
        b = Leases(self.work / "runs", code="c1", worker="h:gpu1:pid2", stale=0.5)
        la = a.acquire("t/1")
        self.assertIsNotNone(la)
        self.assertIsNone(b.acquire("t/1"))
        la._stop.set(); time.sleep(0.7)
        self.assertIsNotNone(b.acquire("t/1"), "stale lease must be taken over")
        a.record_failure("t/1", "x"); a.record_failure("t/1", "y")
        self.assertTrue(a.stopped("t/1"))
        self.assertFalse(Leases(self.work / "runs", code="c2").stopped("t/1"), "new code gets a new budget")

    def test_a_start_reopens_stopped_tasks_twice_per_code(self):
        a = Leases(self.work / "runs", code="c1", worker="h:gpu0:pid1")
        fail = lambda error="x": [a.record_failure("t/1", error) for _ in range(2)]  # noqa: E731
        for _ in range(2):
            fail()
            self.assertTrue(a.stopped("t/1"))
            self.assertEqual(a.restart_failed(), {"reopened": 1, "kept": 0})
            self.assertFalse(a.stopped("t/1"))
            self.assertEqual(a.restart_failed(), {"reopened": 0, "kept": 0})   # 두 번째 노드의 시작은 횟수를 쓰지 않는다
        fail()
        self.assertEqual(a.restart_failed(), {"reopened": 0, "kept": 1})
        self.assertTrue(a.stopped("t/1"))
        self.assertFalse(Leases(self.work / "runs", code="c2").stopped("t/1"))
        a.record_failure("t/2", "GateStop: 20%"); a.record_failure("t/2", "GateStop: 20%")
        self.assertEqual(a.restart_failed()["reopened"], 0)

    def test_a_broken_takeover_neither_kills_the_worker_nor_blocks_the_task(self):
        a = Leases(self.work / "runs", code="c", worker="a:gpu0:pid1", stale=0.0)
        path = a.root / "t~1"; path.mkdir(); time.sleep(0.05)
        with mock.patch.object(shutil, "rmtree", lambda *x, **k: None):   # 옛 주인이 계속 파일을 써서 못 지운 경우
            self.assertIsNone(a.acquire("t/1"))
        guard = a.root / ".takeover-t~1"; guard.mkdir()                   # 넘겨받던 worker 가 죽어 남긴 표시
        self.assertIsNone(a.acquire("t/1"))
        self.assertTrue(guard.exists(), "a takeover in progress is left alone")
        os.utime(guard, (time.time() - 600,) * 2)
        self.assertIsNone(a.acquire("t/1"))
        got = a.acquire("t/1")
        self.assertIsNotNone(got); got.release()

    def test_release_waits_for_the_heartbeat_and_spares_a_new_owner(self):
        a = Leases(self.work / "runs", code="c", worker="a:gpu0:pid1", beat=0.001)
        for _ in range(150):
            a.acquire("t/1").release()
            self.assertFalse((a.root / "t~1").exists(), "a released task must be free at once")
        a.beat = 60
        old = a.acquire("t/1"); shutil.rmtree(a.root / "t~1")
        new = Leases(self.work / "runs", code="c", worker="b:gpu0:pid2").acquire("t/1")
        old.release()
        self.assertTrue((a.root / "t~1/owner.json").exists(), "the new owner keeps its lease")
        self.assertEqual((old.lost(), new.lost()), (True, False)); new.release()

    def test_status_warns_on_restarts_without_progress(self):
        cfg = json.loads(FIXTURE.read_text())
        folder = self.work / "runs/pilot/parse"; folder.mkdir(parents=True)
        (folder / "progress.json").write_text(json.dumps({"starts": 5, "done_at_starts": [7, 7, 7, 7, 7], "done": 7, "code": "old"}))
        text = status.render(self.work / "runs", cfg, Leases(self.work / "runs", code="new"))
        self.assertIn("restarting without progress", text)
        self.assertIn("from code old", text)
        self.assertIn("7/200", text)
        (self.work / "runs/.failures/broken.json").write_text("{not json")
        status.render(self.work / "runs", cfg, Leases(self.work / "runs", code="new"), full=True)


class ClosureTest(unittest.TestCase):
    def test_package_imports_from_a_bare_copy(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            shutil.copytree(ROOT / "src", tmp / "src")
            mods = [f"tailsft_rebuttal.{p.stem}" for p in (ROOT / "src/tailsft_rebuttal").glob("*.py") if p.stem != "__main__"]
            code = "import importlib\n" + "".join(f"importlib.import_module('{m}')\n" for m in mods)
            r = subprocess.run([sys.executable, "-c", code], cwd=tmp, capture_output=True, text=True,
                               env={"PATH": os.environ["PATH"], "PYTHONPATH": str(tmp / "src")})
            self.assertEqual(r.returncode, 0, r.stderr)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_paths_named_in_run_sh_exist(self):
        text = (ROOT / "scripts/run.sh").read_text()
        for rel in ("scripts/cluster_env.sh",):
            self.assertIn(rel, text)
            self.assertTrue((ROOT / rel).is_file())
        self.assertIn("-m tailsft_rebuttal", text)


if __name__ == "__main__":
    unittest.main()
