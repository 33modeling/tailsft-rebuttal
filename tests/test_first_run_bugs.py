"""Eleven bugs found by reading before the first cluster run (12-25), one test class per bug. Small fakes only: no model,
no download, no verl. What the fakes imitate was read from the sources of verl 0.6.1, huggingface_hub 0.36.0,
hydra-core 1.3.2 and math-verify 0.9.0."""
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

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import fixture_exports as fixture  # noqa: E402
from tailsft_rebuttal import __main__ as M  # noqa: E402
from tailsft_rebuttal import analysis, children, data, evaluate, gate, grader, grpo, lease, models, prompts, tasks  # noqa: E402
from tailsft_rebuttal.lease import Leases  # noqa: E402
from tailsft_rebuttal.resume import Interrupted, append, read_json, read_lines, write_json  # noqa: E402

try:
    import torch  # noqa: F401
    import transformers  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False
CONFIG = json.loads((ROOT / "configs/experiment.json").read_text())


class Tmp(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(t.cleanup)
        self.tmp = Path(t.name)


class EosIsUnkTest(unittest.TestCase):
    """OLMo-3 tokenizer_config.json: unk_token = eos_token = <|endoftext|>."""

    class Tok:
        unk_token, unk_token_id = "<|endoftext|>", 100257
        vocab = {"<|endoftext|>": 100257, "<|im_end|>": 100265}

        def convert_tokens_to_ids(self, t):
            return self.vocab.get(t, self.unk_token_id)

    def test_eos_is_kept(self):
        self.assertEqual(prompts.stop_token_ids(self.Tok()), [100257, 100265])

    def test_missing_im_end_is_still_left_out(self):
        t = self.Tok(); t.vocab = {"<|endoftext|>": 100257}
        self.assertEqual(prompts.stop_token_ids(t), [100257])


class GrpoResultTest(Tmp):
    def test_evaluation_reads_what_the_grpo_task_wrote(self):
        work, runs = self.tmp, self.tmp / "runs"
        result = {"selected_step": 36, "last_step": 54, "exported_steps": [18, 36, 54]}
        with mock.patch.object(grpo, "run", lambda *a: result):
            tasks.run(runs, {"id": "grpo/std-s1", "kind": "grpo", "rows": 54}, "c")
        for s in (18, 36, 54):
            fixture.exported_model(work / f"models/grpo-std-s1-u{s}", {"from": f"global_step_{s}"})
        steps = lambda at: [k for k, _ in evaluate.resolve_models(work, runs, f"grpo:std-s1@{at}")]
        self.assertEqual(steps("sel"), ["grpo-std-s1-u36"])
        self.assertEqual(steps("last"), ["grpo-std-s1-u54"])
        self.assertEqual(steps("all"), ["grpo-std-s1-u18", "grpo-std-s1-u36", "grpo-std-s1-u54"])
        with self.assertRaises(RuntimeError):
            evaluate.resolve_models(work, runs, "grpo:std-s2@sel")


class RequirementsTest(Tmp):
    def test_one_antlr_runtime(self):
        lines = [l.split("#")[0].strip() for l in (ROOT / "requirements-h100.txt").read_text().splitlines()]
        pins = dict(l.split("==") for l in lines if "==" in l)
        self.assertIn("math-verify[antlr4_9_3]", pins)        # the 4.9 runtime hydra-core and omegaconf require
        self.assertEqual((pins["hydra-core"], pins["omegaconf"], pins["verl"]), ("1.3.2", "2.3.0", "0.6.1"))

    def test_node_check_imports_the_grpo_entry_point(self):
        """verl itself imports, its trainer does not (what an old hydra-core does): the node must stop at the start."""
        for mod in CONFIG["heavy_imports"]:
            f = self.tmp / (mod.split(".")[0] + "/__init__.py")
            f.parent.mkdir(exist_ok=True); f.write_text("")
        (self.tmp / "verl/trainer").mkdir(); (self.tmp / "verl/trainer/__init__.py").write_text("")
        (self.tmp / "verl/trainer/main_ppo.py").write_text("raise TypeError(\"main() got an unexpected keyword 'version_base'\")")
        code = "import json, sys; from tailsft_rebuttal import node_check as N; print(json.dumps(N.run(sys.argv[1], smi='')[0]))"
        r = subprocess.run([sys.executable, "-c", code, str(ROOT / "configs/experiment.json")], capture_output=True, text=True,
                           env={"PATH": os.environ["PATH"], "PYTHONPATH": f"{self.tmp}:{ROOT / 'src'}"})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(any("main_ppo" in p for p in json.loads(r.stdout)), r.stdout)


class VerlSettingsTest(unittest.TestCase):
    def setUp(self):
        t = next(x for x in tasks.load_config(ROOT / "configs/experiment.json")["tasks"] if x["kind"] == "grpo")
        self.g = t["grpo"]
        self.o = dict(x.split("=", 1) for x in grpo.overrides(t, "/m", Path("/d"), Path("/r"), 8))

    def test_attention_needs_no_flash_attn(self):
        self.assertEqual(self.o.get("+actor_rollout_ref.model.override_config.attn_implementation"), "sdpa")
        # padding removal imports flash_attn.bert_padding on CUDA (verl/utils/attention_utils.py)
        self.assertEqual(self.o["actor_rollout_ref.model.use_remove_padding"], "False")

    def test_padded_rows_come_in_fixed_small_batches(self):
        a, r = "actor_rollout_ref.actor.", "actor_rollout_ref.rollout."
        self.assertEqual(self.o[a + "use_dynamic_bsz"], "False")
        self.assertEqual(self.o[r + "log_prob_use_dynamic_bsz"], "False")
        rows = int(self.o[a + "ppo_micro_batch_size_per_gpu"])
        self.assertEqual(int(self.o[r + "log_prob_micro_batch_size_per_gpu"]), rows)
        # verl: rows per GPU = mini batch x n / GPUs must be a multiple of the micro batch
        self.assertEqual(self.g["mini_batch"] * self.g["n"] // 8 % rows, 0)
        # one float32 copy of the logits of the padded rows (log_softmax under autocast) stays under 10 GB
        self.assertLess(rows * (self.g["prompt_len"] + self.g["response_len"]) * 100278 * 4, 10e9)


class OneWorkerPerNodeTest(Tmp):
    HOLD = ("import sys, time, signal\nfrom tailsft_rebuttal import node_lock\nassert node_lock.take()\n"
            "signal.signal(signal.SIGTERM, lambda *a: (print('worker got TERM', flush=True), sys.exit(130)))\n"
            "print('first worker at work', flush=True)\ntime.sleep(float(sys.argv[1]))\n")

    def setUp(self):
        super().setUp()
        self.repo, self.work = self.tmp / "repo", self.tmp / "gv/work"
        shutil.copytree(ROOT, self.repo, ignore=shutil.ignore_patterns("runs", "__pycache__", ".git"))
        (self.repo / "configs/experiment.json").write_text(json.dumps({**CONFIG, "heavy_imports": []}))
        shutil.copytree(ROOT / "tests/fake_gpu/torch", self.repo / "src/torch")   # the GPU check must not use a real GPU here
        self.lock = self.tmp / "node.lock"
        values = dict(GV=self.tmp / "gv", WORK=self.work, PY=sys.executable, CODE="test", NODE_LOCK=self.lock, GPU_DEV=self.tmp / "dev")
        (self.repo / ".cluster_env.local.sh").write_text("".join(f"{k}={v}\n" for k, v in values.items()))
        (self.work / "logs").mkdir(parents=True)
        (self.work / ".setup.done").write_text("now test host\n")
        smi = self.tmp / "bin/nvidia-smi"; smi.parent.mkdir()
        smi.write_text("#!/bin/sh\necho 0\n"); smi.chmod(0o755)
        (self.tmp / "dev").mkdir()
        self.env = dict(os.environ, PATH=f"{smi.parent}:{os.environ['PATH']}", TAILSFT_REBUTTAL_WAIT_SECONDS="0.2")

    def first_worker(self, seconds):
        log = self.work / "logs/queue-first.log"
        env = dict(self.env, PYTHONPATH=str(self.repo / "src"), TAILSFT_REBUTTAL_NODE_LOCK=str(self.lock),
                   TAILSFT_REBUTTAL_WORKER_LOG=str(log))
        with open(log, "ab") as h:
            p = subprocess.Popen([sys.executable, "-c", self.HOLD, str(seconds)], env=env, stdout=h, stderr=h, start_new_session=True)
        self.addCleanup(lambda: (p.kill(), p.wait()))
        while "at work" not in log.read_text():
            time.sleep(0.05)
            self.assertIsNone(p.poll(), log.read_text())
        return p, log

    def run_sh(self):
        p = subprocess.Popen(["bash", str(self.repo / "scripts/run.sh")], env=self.env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, start_new_session=True)
        self.addCleanup(lambda: (p.kill(), p.wait()))
        return p

    def test_run_sh_again_after_an_ssh_drop(self):
        """The whole path with real workers (template example tasks): start, drop the shell, start again."""
        shutil.copy(ROOT / "tests/fixtures/template_experiment.json", self.repo / "configs/experiment.json")
        self.env.update(TAILSFT_REBUTTAL_STEP_SLEEP="0.02")
        shell = self.run_sh()
        queue = lambda: "".join(f.read_text() for f in (self.work / "logs").glob("queue-*.log"))
        until = time.monotonic() + 20
        while " start " not in queue() and time.monotonic() < until:
            time.sleep(0.1)
        shell.send_signal(signal.SIGHUP); shell.wait(20); shell.stdout.close()
        follower = self.run_sh()
        out = follower.communicate(timeout=50)[0]
        self.assertEqual(follower.returncode, 0, out)
        self.assertNotIn("worker started", out, "a second worker on the same GPUs")
        self.assertIn("a worker already runs on this node", out)
        self.assertEqual(len({l.split()[1] for l in queue().splitlines() if " start " in l}), 1)
        self.assertIn("tasks done 2/2", out)

    def test_second_run_sh_follows_the_live_worker(self):
        first, _ = self.first_worker(4)
        threading.Thread(target=first.wait, daemon=True).start()
        follower = self.run_sh()
        out = follower.communicate(timeout=50)[0]
        self.assertEqual(follower.returncode, 4, out)
        self.assertIn("INCOMPLETE", out)
        self.assertIn("a worker already runs on this node", out)
        self.assertIn("first worker at work", out)
        self.assertNotIn("worker started", out)
        self.assertIn("report: ", out)
        self.assertFalse((self.work / "runs/prep").exists(), "a second worker took a task")

    def test_launcher_checks_actual_queue_and_preserves_worker_errors(self):
        shutil.copy(ROOT / "tests/fixtures/template_experiment.json", self.repo / "configs/experiment.json")
        # Intercept only worker startup. Exercise the real status, report and exit paths.
        nice = self.tmp / "bin/nice"
        nice.write_text('#!/bin/sh\nexit "$WORKER_RC"\n')
        nice.chmod(0o755)
        for worker_rc, expected in ((0, 4), (137, 137), (130, 130), (1, 1)):
            with self.subTest(worker_rc=worker_rc):
                self.env["WORKER_RC"] = str(worker_rc)
                launcher = self.run_sh()
                out = launcher.communicate(timeout=50)[0]
                self.assertEqual(launcher.returncode, expected, out)
                self.assertIn("INCOMPLETE: 2/2", out)
                self.assertIn("report: ", out)

    def test_real_launcher_reclaims_stale_setup_without_installing(self):
        shutil.copy(ROOT / "tests/fixtures/template_experiment.json", self.repo / "configs/experiment.json")
        (self.work / ".setup.done").unlink()
        lock = self.work / ".setup.lock"
        lock.mkdir()
        os.utime(lock, (1, 1))
        # Never invoke pip. Only the bootstrap package calls are substituted.
        fake = self.tmp / "bin/fake-python"
        fake.write_text('#!/bin/sh\nif [ "$1 $2" = "-m pip" ]; then echo fake; exit 0; fi\n'
                        f'exec "{sys.executable}" "$@"\n')
        fake.chmod(0o755)
        with (self.repo / ".cluster_env.local.sh").open("a") as env:
            env.write(f"PY={fake}\n")
        launcher = self.run_sh()
        out = launcher.communicate(timeout=50)[0]
        self.assertEqual(launcher.returncode, 0, out)
        self.assertIn("tasks done 2/2", out)
        self.assertIn(" test ", (self.work / ".setup.done").read_text())
        self.assertFalse(lock.exists())

    def test_ctrl_c_stops_the_followed_worker(self):
        first, log = self.first_worker(60)
        threading.Thread(target=first.wait, daemon=True).start()
        p = self.run_sh()
        for line in p.stdout:
            if "first worker at work" in line:
                break
        p.send_signal(signal.SIGINT)
        self.assertEqual(p.wait(30), 130)
        self.assertIn("worker got TERM", log.read_text())
        p.stdout.close()

    def test_worker_process_refuses_a_busy_node(self):
        first, _ = self.first_worker(60)
        argv = [sys.executable, "-m", "tailsft_rebuttal", "--work", str(self.work), "--config",
                str(ROOT / "tests/fixtures/template_experiment.json"), "worker", "--wait"]
        env = dict(self.env, PYTHONPATH=str(self.repo / "src"), TAILSFT_REBUTTAL_NODE_LOCK=str(self.lock))
        self.assertEqual(subprocess.run(argv, env=env, capture_output=True, timeout=40).returncode, 3)
        self.assertFalse((self.work / "runs/pilot").exists())
        first.kill(); first.wait()                    # the kernel frees the lock with the process: nothing to clear by hand
        self.assertEqual(subprocess.run(argv, env=env, capture_output=True, timeout=40).returncode, 0)


class PilotAfterPromptFixTest(Tmp):
    def setUp(self):
        super().setUp()
        self.answer, self.generated = "no box here", 0
        self.prep()
        self.task = {"id": "pilot/eval-format", "kind": "eval", "model": "pilot", "bench": "pilot", "gate": {"min_ok": 0.8}}

        def fake_run(jobs, folder, **kw):             # the gen children: every row of the spec, under its setting
            for f in Path(folder).glob("spec-*.json"):
                spec = json.loads(f.read_text())
                for m in spec["models"]:
                    append(Path(spec["out_dir"]) / m["key"] / "shard-0.jsonl",
                           [{"pid": r["pid"], "seed": r["seed"], "texts": [self.answer], "finish": ["stop"], "ntok": [3],
                             **({"setting": m["setting"]} if "setting" in m else {})} for r in spec["rows"]])
            self.generated += 1
        for p in (mock.patch.object(children, "run", fake_run), mock.patch.object(children, "gpu_ids", lambda: ["0"]),
                  mock.patch.object(models, "resolve", lambda *a, **k: self.tmp / "hub"),
                  mock.patch.object(data, "prep", self.prep)):
            p.start(); self.addCleanup(p.stop)

    def prep(self, work=None, log=None):
        rows = [{"pid": i, "user": prompts.user_message(f"p{i}"), "gold": "7", "level": 5} for i in range(100)]
        (self.tmp / "data/eval").mkdir(parents=True, exist_ok=True)
        (self.tmp / "data/eval/m500.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        write_json(self.tmp / "data/DONE.json", {"prompts": prompts.fingerprint()} if hasattr(prompts, "fingerprint") else {})

    def go(self, **kw):
        return evaluate.run(self.tmp, self.tmp / "runs", {**self.task, **kw}, "c", lambda **k: None)

    def test_fixed_prompt_makes_new_answers(self):
        with self.assertRaises(gate.GateStop):
            self.go()
        with self.assertRaises(gate.GateStop):        # nothing changed: the same answers, no GPU time
            self.go()
        self.assertEqual(self.generated, 1)
        self.answer = "so \\boxed{7}"
        with mock.patch.object(prompts, "INSTRUCTION", "Put the answer in \\boxed{}"):
            r = self.go()["pilot"]
            self.assertEqual((self.generated, r["samples"], r["boxed_rate"]), (2, 100, 1.0))
            user = json.loads((self.tmp / "data/eval/m500.jsonl").read_text().splitlines()[0])["user"]
            self.assertIn("Put the answer", user, "the data still holds the old prompt")

    def test_other_evaluations_refuse_a_changed_prompt(self):
        self.answer = "so \\boxed{7}"
        self.go()
        with mock.patch.object(prompts, "INSTRUCTION", "other"), self.assertRaisesRegex(RuntimeError, "prompt format changed"):
            self.go(gate=None)

    def test_new_grader_scores_again_without_new_answers(self):
        self.answer = "so \\boxed{7}"
        self.go()
        f = self.tmp / "runs/pilot/eval-format/scored/pilot.jsonl"
        with mock.patch.object(grader, "version", lambda: "next"), \
                mock.patch.object(evaluate, "grade_many", lambda pairs, **k: [False] * len(pairs)):
            self.go()
        rows = read_lines(f)
        self.assertEqual((self.generated, len(rows), {r["grader"] for r in rows}, any(r["correct"][0] for r in rows)),
                         (1, 100, {"next"}, False))


class SnapshotWithoutWeightsTest(Tmp):
    """huggingface_hub 0.36 _snapshot_download.py: no repo info -> an existing snapshot folder is returned unchecked."""

    def test_next_mirror_is_used(self):
        snap = self.tmp / "snap"; snap.mkdir()
        for f in ("config.json", "tokenizer.json"):
            (snap / f).write_text("{}")
        parts = [f"model-0000{i}-of-00002.safetensors" for i in (1, 2)]
        (snap / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"a": parts[0], "b": parts[1]}}))
        asked = []

        def download(name, revision, endpoint, allow=None):
            asked.append(endpoint)
            if endpoint == "https://good" and not allow:
                for f in parts:
                    (snap / f).write_text("x")
            return str(snap)
        env = {"TAILSFT_REBUTTAL_LOCAL_MODELS": str(self.tmp / "none"), "TAILSFT_REBUTTAL_HF_ENDPOINTS": "https://down https://down2"}
        with mock.patch.dict(os.environ, env):
            self.assertEqual(models.resolve("o/m", "r", download=download, allow_patterns=["*.json"]), snap)
            with self.assertRaisesRegex(RuntimeError, "lacks model-00001"):
                models.resolve("o/m", "r", download=download)
            (snap / parts[0]).write_text("x")
            os.environ["TAILSFT_REBUTTAL_HF_ENDPOINTS"] = "https://down https://good"
            asked.clear()
            self.assertEqual(models.resolve("o/m", "r", download=download), snap)
            self.assertEqual(asked, ["https://down", "https://good"])
            asked.clear()
            models.resolve("o/m", "r", download=download)      # complete: a dead first mirror is fine
            self.assertEqual(asked, ["https://down"])


class LostLeaseTest(Tmp):
    def pair(self):
        a = Leases(self.tmp / "runs", code="c", worker="a:gpu0:pid1", beat=0.1, stale=0.5)
        b = Leases(self.tmp / "runs", code="c", worker="b:gpu0:pid2", beat=0.1, stale=0.5)
        return a, b

    def take_over(self, la, b):
        """The old owner's writes stop for longer than `stale`; b takes the task; then the old owner wakes up."""
        write = lease.Lease._write
        with mock.patch.object(lease.Lease, "_write", lambda self: write(self) if self.leases is b else None):
            time.sleep(0.8)
            lb = b.acquire("sft/x")        # before the old owner wakes up, however loaded the computer is
        self.assertIsNotNone(lb)
        time.sleep(0.4)
        return lb

    def owner(self):
        return read_json(self.tmp / "runs/.leases/sft~x/owner.json")["worker"]

    def test_old_owner_neither_overwrites_nor_removes(self):
        a, b = self.pair()
        la = a.acquire("sft/x")
        lb = self.take_over(la, b)
        self.assertEqual(self.owner(), "b:gpu0:pid2")
        la.release()
        self.assertEqual(self.owner(), "b:gpu0:pid2")
        self.assertEqual((la.lost(), lb.lost()), (True, False))
        lb.release()
        self.assertFalse((self.tmp / "runs/.leases/sft~x").exists())

    def test_worker_stops_without_completing_or_failing(self):
        a, b = self.pair()
        got = []

        def result(*args):                            # the task's own work: overtaken before it can finish
            got.append(self.take_over(None, b))
            return {}
        t = {"id": "sft/x", "kind": "sft", "rows": 1}
        with mock.patch.object(tasks, "_sft", result):
            M.worker(self.tmp / "runs", {"tasks": [t]}, a, False)
        self.assertEqual(len(got), 1)
        self.assertFalse((self.tmp / "runs/sft/x/COMPLETE.json").exists())
        self.assertEqual(a.failure_count("sft/x"), 0)
        self.assertEqual(self.owner(), "b:gpu0:pid2")
        got[0].release()

    def test_children_end_at_once_and_leave_the_folder_alone(self):
        a, b = self.pair()
        la = a.acquire("sft/x")
        lease.set_current(la); self.addCleanup(lease.set_current, None)
        folder = self.tmp / "runs/sft/x"
        lb = []
        takeover = threading.Timer(0.2, lambda: lb.append(self.take_over(la, b)))
        takeover.start()
        self.addCleanup(takeover.join, 20)
        t0 = time.monotonic()
        with mock.patch.object(children, "LEASE_CHECK", 0.1), self.assertRaises(lease.LeaseLost):
            children.run([("w", [sys.executable, "-c", "import time; time.sleep(60)"], dict(os.environ))], folder, poll=30)
        self.assertLess(time.monotonic() - t0, 20)
        self.assertFalse((folder / "STOP").exists(), "a STOP file would stop the new owner")
        # An old owner can notice the replacement while the new owner is still syncing its files.
        takeover.join(timeout=20)
        self.assertFalse(takeover.is_alive())
        self.assertEqual(len(lb), 1)
        lb[0].release()

    def test_child_process_sees_the_loss(self):
        a, b = self.pair()
        la = a.acquire("sft/x")
        lease.set_current(la); env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), **lease.handle()); lease.set_current(None)
        argv = [sys.executable, "-c", "from tailsft_rebuttal import lease; lease.check(); print('ok')"]
        self.assertEqual(subprocess.run(argv, env=env, capture_output=True).returncode, 0)
        lb = self.take_over(la, b)
        r = subprocess.run(argv, env=env, capture_output=True, text=True)
        self.assertIn("LeaseLost", r.stderr)
        lb.release()

    @unittest.skipUnless(HAVE_TORCH, "torch/transformers not installed here")
    def test_sft_save_leaves_the_new_owners_checkpoint(self):
        from tailsft_rebuttal import sft
        run = self.tmp / "run"
        write_json(run / "ckpt/latest.json", {"step": 9, "dir": "step_0000009"})
        (run / "ckpt/step_0000009").mkdir()
        model = torch.nn.Linear(2, 2)
        opt = torch.optim.AdamW(model.parameters())
        with mock.patch.dict(os.environ, {"TAILSFT_REBUTTAL_LEASE": f"{self.tmp / 'gone'}|token"}), self.assertRaises(Interrupted):
            sft.save_ckpt(run, 5, model, opt, 0)
        self.assertEqual(read_json(run / "ckpt/latest.json")["step"], 9)
        self.assertTrue((run / "ckpt/step_0000009").is_dir())


class GrpoLastStepTest(Tmp):
    def test_no_extra_step_after_a_stop_at_the_end(self):
        """verl 0.6.1 fit(): after a resume, global_steps += 1 and one batch before the end is checked."""
        runs = self.tmp / "runs"
        for name in ("train", "val"):
            (self.tmp / "data/grpo").mkdir(parents=True, exist_ok=True)
            (self.tmp / f"data/grpo/{name}.jsonl").write_text(json.dumps({"problem": "p", "answer": "1"}) + "\n")
        fixture.exported_model(self.tmp / "models/sft-x-final")
        task = {"id": "grpo/std-s1", "init": "x", "seed": 1, "grpo": {**CONFIG["study"]["grpo"], "save_freq": 264}}
        folder = runs / "grpo/std-s1"
        starts = []

        def verl(jobs, f, **kw):
            last = (grpo.latest_step(folder / "ckpt") or 263) + 1
            starts.append(last)
            fixture.checkpoint(folder, last)
            with open(folder / "logs/verl.log", "a") as h:      # three overlong prompts fewer: 264 steps, not 267
                h.write("(TaskRunner pid=9) Total training steps: 264\n")
            if len(starts) == 1:
                raise Interrupted("SIGINT")           # verl ended by itself, but the STOP file was there

        def merge(step_dir, out, py=None):
            fixture.merge(step_dir, out)
        go = lambda: grpo.run(self.tmp, runs, task, "c", lambda **k: None)
        with mock.patch.object(children, "run", verl), mock.patch.object(grpo, "merge", merge), \
                mock.patch.object(children, "gpu_ids", lambda: ["0"]), \
                mock.patch.object(grpo, "expected_validation", return_value=fixture.plan()), \
                mock.patch.object(grpo, "write_parquet", lambda rows, path: Path(path).write_text("")), \
                mock.patch.object(grpo.subprocess, "run", lambda *a, **k: None):
            with self.assertRaises(Interrupted):
                go()
            r = go()
        self.assertEqual(starts, [264], "verl trained past its last step")
        self.assertEqual((r["last_step"], r["exported_steps"]), (264, [264]))

    def test_configured_steps_without_a_log(self):
        task = {"grpo": {"expected_steps": 267}}
        (self.tmp / "ckpt").mkdir()
        self.assertFalse(grpo.trained(self.tmp, task))
        for step, end in ((252, False), (267, True)):
            (self.tmp / "ckpt/latest_checkpointed_iteration.txt").write_text(str(step))
            self.assertEqual(grpo.trained(self.tmp, task), end)


class HolmDecisionTest(Tmp):
    def decide(self, p, arms=("std", "tail", "rand", "cur")):
        cfg = {"study": CONFIG["study"]}
        prereg = json.loads((ROOT / "configs/prereg.json").read_text())
        draws = np.zeros(1000); draws[:int(1000 * p)] = 2 * prereg["margin_pp"]

        def primary(runs, tag, k, l5, temps=None):
            return [("m500", {0: 1.0})] if tag.split("-")[0] in arms and not tag.startswith("grpo") else None
        with mock.patch.object(analysis, "primary", primary), mock.patch.object(analysis, "boot_diff", lambda a, b, **k: (0.0, draws)):
            return analysis.tests(self.tmp, self.tmp / "runs", cfg, prereg)

    def test_equivalent_follows_the_adjusted_p(self):
        out = self.decide(0.038)
        for k in ("H1_random", "H1b_current", "H2_fewer_examples"):
            self.assertAlmostEqual(out[k]["p_tost_holm"], 0.114)
            self.assertFalse(out[k]["equivalent"], k)
            self.assertTrue(out[k]["equivalent_unadjusted"])
        self.assertTrue(self.decide(0.01)["H1_random"]["equivalent"])

    def test_early_report_adjusts_for_the_whole_family(self):
        out = self.decide(0.02, arms=("std", "tail", "rand"))    # cur has not finished
        self.assertNotIn("H1b_current", out)
        self.assertAlmostEqual(out["H1_random"]["p_tost_holm"], 0.06)
        self.assertFalse(out["H1_random"]["equivalent"] or out["H1_random"]["family_complete"])


if __name__ == "__main__":
    unittest.main()
