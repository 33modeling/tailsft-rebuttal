"""Local faults only: tiny files, CPU RNG and a fake sampling backend."""
import errno
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tailsft_rebuttal import checkpoints as ck, children, evaluate, gen, h100_recovery as rec
from tailsft_rebuttal import inference, initce, lease, operations, reliability, resume, rng_state


class Reliability(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.folder = self.work / "runs/sft/a"
        self.root = self.folder / "ckpt"
        self.root.mkdir(parents=True)

    def state(self, step, spec=None):
        name = f"step_{step:07d}"
        folder = self.root / name
        folder.mkdir()
        (folder / ".metadata").write_bytes(b"metadata")
        (folder / "rank.distcp").write_bytes(b"weights")
        resume.append(self.folder / "steps.jsonl", [{"step": step - 1}])
        return ck.sft_record(self.root, name, step, spec or {})

    def test_sigkill_during_either_pointer_write(self):
        ck.publish_sft(self.root, self.state(1))
        ck.publish_sft(self.root, self.state(2))
        resume.write_json(self.folder / "request.json", self.state(3))
        script = """
from pathlib import Path
import os, sys, signal
from tailsft_rebuttal import resume, checkpoints as ck
folder = Path(sys.argv[1])
replace = os.replace
def die(src, dst):
    if dst.name == sys.argv[2]:
        os.kill(os.getpid(), signal.SIGKILL)
    replace(src, dst)
os.replace = die
ck.publish_sft(folder / 'ckpt', resume.read_json(folder / 'request.json'))
"""
        for key, expected in (("latest.json", 2), ("previous.json", 3)):
            killed = subprocess.run([sys.executable, "-c", script, str(self.folder), key], timeout=12,
                                    env=dict(os.environ, PYTHONPATH=str(ROOT / "src")))
            self.assertEqual(killed.returncode, -signal.SIGKILL)
            self.assertEqual(ck.choose_sft(self.root, {})["step"], expected)
            self.assertEqual(resume.read_json(self.root / "latest.json")["fallback"]["step"], expected - 1)
        (self.root / "step_0000003/rank.distcp").write_bytes(b"damaged")
        self.assertEqual(ck.choose_sft(self.root, {})["step"], 2)

    def test_restore_rank_rng_and_incomplete_rank_set(self):
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch for CPU RNG")
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            original = rng_state.capture()
            try:
                random.seed(9)
                np.random.seed(10)
                torch.random.default_generator.manual_seed(11)
                folder = self.root / self.state(1)["dir"]
                rng_state.save(folder, rng_state.capture(), 0, 2)
                with self.assertRaisesRegex(ValueError, "incomplete rank"):
                    ck.inventory(folder, "sft")
                rng_state.save(folder, rng_state.capture(), 1, 2)
                record = {"files": ck.inventory(folder, "sft")}
                draw = lambda: (random.random(), np.random.random(), torch.rand(5).tolist())
                expected = draw()
                draw()
                rng_state.load(folder, record, 0, 2)
                self.assertEqual(draw(), expected)
                with self.assertRaisesRegex(RuntimeError, "rank count changed"):
                    rng_state.load(folder, record, 0, 1)
            finally:
                rng_state.restore(original)

    def test_same_length_input_mutation_blocks_replay(self):
        path = self.work / "train_tok.npz"
        path.write_bytes(b"1234")
        spec = dict(data=str(self.work))
        ck.publish_sft(self.root, self.state(1, spec))
        path.write_bytes(b"1235")
        with self.assertRaisesRegex(RuntimeError, "inputs changed"):
            ck.choose_sft(self.root, spec)

    def test_retry_transient_storage_and_fence_lost_lease(self):
        target = self.work / "marker"
        resume.write_json(target, {"v": 1})
        original = os.replace
        calls = []
        def replace(src, dst):
            calls.append(src)
            if len(calls) == 1:
                raise OSError(errno.ESTALE, "stale handle")
            original(src, dst)
        with mock.patch.object(os, "replace", side_effect=replace), mock.patch.object(rec.time, "sleep"):
            resume.write_json(target, {"v": 2})
            self.assertEqual(len(calls), 2)
            self.assertEqual(resume.read_json(target), {"v": 2})
            calls.clear()
            guard = mock.Mock(side_effect=[None, None, lease.LeaseLost("lost")])
            with self.assertRaises(lease.LeaseLost):
                resume.write_json(target, {"v": 3}, guard=guard)
            self.assertEqual(resume.read_json(target), {"v": 2})
            self.assertEqual(len(calls), 1)
        self.assertFalse(list(self.work.glob("*.tmp")))

    def test_storage_read_exhaustion_is_not_a_missing_checkpoint(self):
        with mock.patch.object(Path, "read_bytes", side_effect=OSError(errno.EIO, "read error")) as read, \
                mock.patch.object(rec.time, "sleep"), self.assertRaises(OSError):
            ck.choose_sft(self.root, {})
        self.assertEqual(read.call_count, 4)

    def test_chatty_driver_cannot_mask_stalled_updates(self):
        run = NS(row={"progress_at": time.time() - 120})
        (self.folder / "noisy.log").write_text("alive")
        with mock.patch.object(children, "STALL_SECONDS", 60):
            with self.assertRaises(children.Stalled):
                reliability.check_progress(self.folder, run)
            (self.root / "writing.distcp").write_bytes(b"x")
            reliability.check_progress(self.folder, run)

    def test_oom_only_splits_requests_and_keeps_order_and_cap(self):
        policy = self.folder / "batch.json"
        calls = []
        def predict(batch):
            calls.append(len(batch))
            if len(batch) > 2:
                raise RuntimeError("CUDA out of memory")
            return [i * 2 for i in batch]
        out = [x for b in inference.batches(list(range(9)), predict, policy) for x in b]
        self.assertEqual(out, list(range(0, 18, 2)))
        self.assertEqual(calls[:3], [9, 4, 2])
        self.assertEqual(inference.batch_limit(policy, 32), 2)
        for error, batch in (("CUDA out of memory", [1]), ("shape mismatch", [1, 2])):
            with self.assertRaisesRegex(RuntimeError, error):
                list(inference.batches(batch, mock.Mock(side_effect=RuntimeError(error)), policy))

    def test_generation_oom_does_not_change_seeds_or_sampling(self):
        base, params, prompt = gen._fake()
        calls = []
        class Limited(base):
            def generate(self, prompts, params, **kwargs):
                calls.append([(p.seed, p.n, p.max_tokens) for p in params])
                if len(prompts) > 2:
                    raise RuntimeError("CUDA out of memory")
                return super().generate(prompts, params, **kwargs)
        spec = dict(models=[dict(key="m", path="dummy", setting="v")], folder=str(self.folder), out_dir=str(self.work),
                    rows=[dict(pid=i, seed=3, user="test") for i in range(5)],
                    sampling=dict(n=4, max_model_len=64, max_tokens=32, top_p=1., temperature=.8))
        path = self.folder / "spec.json"
        resume.write_json(path, spec)
        with mock.patch.dict(os.environ, {gen.FAKE: "1"}), mock.patch.object(gen, "_fake", return_value=(Limited, params, prompt)):
            self.assertEqual(gen.main(["--spec", str(path), "--shard", "0", "--of", "1"]), 0)
        self.assertEqual(calls[0], [r for batch in calls[1:] for r in batch])
        self.assertEqual(len(evaluate.saved(self.work, "m", "v", n=4)), 5)

    def test_duplicate_generations_are_idempotent_only_if_identical(self):
        path = self.work / "m/shard-0.jsonl"
        row = dict(pid=1, seed=1, texts=["x"], finish=["stop"], ntok=[1], setting="s")
        resume.append(path, [row, row])
        self.assertEqual(evaluate.saved(self.work, "m", "s", n=1), [row])
        resume.append(path, [dict(row, texts=["y"])])
        with self.assertRaisesRegex(RuntimeError, "conflicting generations"):
            evaluate.saved(self.work, "m", "s", n=1)

    def test_initial_ce_collision_and_gap(self):
        row = dict(i=1, n=3, ce=.5)
        resume.append(self.folder / "shard-0.jsonl", [row, row])
        self.assertTrue(np.isnan(initce.merge(self.folder, 2)[0]))
        resume.append(self.folder / "shard-1.jsonl", [dict(row, ce=.6)])
        with self.assertRaisesRegex(RuntimeError, "conflicting"):
            initce.merge(self.folder, 2)

    def test_duplicate_training_selections_stop_publication(self):
        log = self.folder / "steps.jsonl"
        resume.append(log, [{"step": 0, "sel": [{"ids": [1, 1], "ce": [1, 2], "margin": [2, 2], "keep": [1, 0]}]}])
        with self.assertRaisesRegex(ValueError, "duplicate selection"):
            ck.history_digest(log, 1)

    def test_incompatible_config_does_not_burn_retry_budget(self):
        queue = lease.Leases(self.work / "runs", code="one")
        queue.record_failure("sft/a", "incompatible checkpoint")
        self.assertTrue(queue.stopped("sft/a"))
        self.assertEqual(queue.restart_failed()["reopened"], 0)
        newer = lease.Leases(self.work / "runs", code="two")
        self.assertFalse(newer.stopped("sft/a"))

    def test_missing_table_budget_and_later_conflict_are_reported(self):
        runs = self.work / "runs"
        cfg = {"tasks": [dict(id="sft/a", name="a", kind="sft", sft={"seed": 3}),
                         dict(id="eval/m", model="base", kind="eval", bench="m500")]}
        rows = [dict(id=t["id"], state="DONE", stuck=False) for t in cfg["tasks"]]
        resume.write_json(self.folder / "DONE.json", {"steps": 3})
        resume.write_json(self.folder / "COMPLETE.json", {"result": {"plan": {"total_steps": 4}, "history": "x"}})
        resume.write_json(runs / "eval/m/COMPLETE.json", {"result": {"base": {"tables": {}}}})
        operations.publish(runs, rows, cfg)
        manifest = self.work / ".h100-ops/reproduction.json"
        first = resume.read_json(manifest)
        self.assertTrue(any("budgets differ" in issue for issue in first["issues"]))
        self.assertTrue(any("missing table" in issue for issue in first["issues"]))
        resume.write_json(self.folder / "COMPLETE.json", {"result": {"plan": {"total_steps": 4}, "history": "y"}})
        operations.publish(runs, rows, cfg)
        self.assertTrue(any("prior result conflict" in issue for issue in resume.read_json(manifest)["issues"]))

    def test_checkpoint_cost_and_affinity(self):
        runs = self.work / "runs"
        task = dict(id="eval/m", model="base", kind="eval")
        root = runs / "eval/m"
        root.mkdir(parents=True)
        (root / "sample").write_bytes(b"bytes")
        with mock.patch.object(children, "gpu_ids", return_value=[]):
            with operations.track(runs, task, "abc"):
                reliability.log_cost(root, root, .5)
            rows = list(self.work.glob(".h100-ops/workers/*.json"))
            row = resume.read_json(rows[0])
            self.assertEqual(row["save_bytes"], 5)
            other = dict(task, id="eval/other", model="pilot")
            leases = NS(failure_count=lambda k: 0)
            self.assertEqual(operations.ordered(runs, [other, task], {}, leases, None)[0], task)

    def test_estimate_from_equivalent_fresh_work_only(self):
        runs = self.work / "runs"
        a = dict(id="eval/a", kind="eval", bench="aime", rows=360)
        b = dict(a, id="eval/b")
        operations._record_duration(runs, a, dict(elapsed=100, gpus=8, restarts=1))
        self.assertIsNone(operations.estimate(runs, b))
        operations._record_duration(runs, a, dict(elapsed=200, gpus=8))
        self.assertEqual(operations.estimate(runs, b), 200)
        self.assertIsNone(operations.estimate(runs, dict(b, rows=1500)))

    def test_replayed_tail_is_not_accepted_as_final(self):
        log = self.folder / "steps.jsonl"
        resume.append(log, [{"step": 0}, {"step": 1}, {"step": 1}])
        self.assertTrue(ck.history_digest(log, 2))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            ck.history_digest(log, 2, final=True)
