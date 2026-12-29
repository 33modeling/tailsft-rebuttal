"""Recovery at the train/export boundary. No model loading or cluster required."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tailsft_rebuttal import children, grpo, models, tasks
from tailsft_rebuttal.resume import Interrupted, read_json, write_json


class Recovery(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.runs = self.work / "runs"
        self.models = self.work / "models"
        self.config = tasks.load_config(ROOT / "configs/experiment.json")
        self.task = next(t for t in self.config["tasks"] if t["kind"] == "grpo")
        self.folder = self.runs / self.task["id"]
        self.ckpt = self.folder / "ckpt"
        self.pointer = self.ckpt / "latest_checkpointed_iteration.txt"
        self.marker = self.folder / "TRAINED.json"
        self.done = self.folder / "COMPLETE.json"
        self.val = self.folder / "val"
        self.val.mkdir(parents=True)
        (self.folder / "data").mkdir()
        (self.folder / "data/val.parquet").touch()
        (self.folder / "logs").mkdir()
        (self.folder / "logs/verl.log").write_text("Total training steps: 36\n")
        write_json(self.models / f"sft-{self.task['init']}-final/EXPORT.json", {})
        self.run_child = self.patch(children, "run")
        self.patch(children, "gpu_ids", return_value=["0"])
        self.patch(grpo.subprocess, "run")
        self.patch(grpo, "merge", side_effect=lambda src, out: write_json(Path(out) / "EXPORT.json", {"from": str(src)}))
        env = mock.patch.dict(os.environ, {"RAY_TMPDIR": str(self.work / "ray")})
        env.start()
        self.addCleanup(env.stop)

    def patch(self, obj, attr, **kw):
        p = mock.patch.object(obj, attr, **kw)
        self.addCleanup(p.stop)
        return p.start()

    def checkpoint(self, n):
        (self.ckpt / f"global_step_{n}/actor").mkdir(parents=True)
        self.pointer.write_text(str(n))
        (self.val / f"{n}.jsonl").write_text('{"score": 1}\n')

    def go(self, code="new"):
        tasks.run(self.runs, self.task, code)
        return read_json(self.done)["result"]

    def test_exit_zero_before_last_step_preserves_resume_and_retries(self):
        self.run_child.side_effect = lambda *a, **kw: self.checkpoint(18)
        with self.assertRaisesRegex(RuntimeError, "expected 36"):
            self.go("old")
        self.assertFalse(self.marker.exists())
        self.assertFalse(self.done.exists())
        self.assertTrue((self.ckpt / "global_step_18/actor").is_dir())
        write_json(self.marker, {"latest": 18})  # left by older code after an early return
        self.run_child.side_effect = lambda *a, **kw: self.checkpoint(36)
        result = self.go()
        self.assertEqual((result["last_step"], result["exported_steps"]), (36, [18, 36]))
        self.assertEqual(result["selected_step"], 18)

    def test_missing_final_checkpoint_never_selects_an_older_export(self):
        self.checkpoint(18)
        self.pointer.write_text("36")
        (self.val / "36.jsonl").write_text('{"score": 1}\n')
        with self.assertRaisesRegex(RuntimeError, "missing final"):
            self.go()
        self.run_child.assert_not_called()
        self.assertFalse(self.done.exists())
        self.assertTrue((self.ckpt / "global_step_18/actor").is_dir())

    def test_interruption_during_export_does_not_retrain(self):
        self.checkpoint(36)
        with mock.patch.object(grpo, "merge", side_effect=Interrupted("stop")):
            with self.assertRaises(Interrupted):
                self.go("old")
        self.assertFalse(self.done.exists())
        self.assertTrue((self.ckpt / "global_step_36/actor").is_dir())
        self.assertEqual(self.go()["last_step"], 36)
        self.run_child.assert_not_called()

    def test_interruption_after_thinning_does_not_retrain(self):
        self.checkpoint(36)
        with mock.patch.object(grpo, "select", side_effect=Interrupted("stop")):
            with self.assertRaises(Interrupted):
                self.go("old")
        self.assertFalse(self.done.exists())
        self.assertFalse((self.ckpt / "global_step_36").exists())
        self.assertEqual(self.go()["last_step"], 36)
        self.run_child.assert_not_called()

    def test_truncated_validation_does_not_consume_last_shards(self):
        self.checkpoint(36)
        (self.val / "36.jsonl").write_bytes(b'{"score":0}\n{"score":')
        self.assertNotIn(36, grpo.val_means(self.val))
        with self.assertRaisesRegex(RuntimeError, "incomplete validation"):
            self.go()
        self.assertFalse(self.done.exists())
        self.assertTrue((self.ckpt / "global_step_36/actor").is_dir())

    def test_unpublished_directory_and_invalid_pointer(self):
        self.checkpoint(18)
        (self.ckpt / "global_step_36/actor").mkdir(parents=True)
        self.pointer.write_text("")
        with self.assertRaisesRegex(RuntimeError, "checkpoint pointer"):
            self.go()
        self.run_child.assert_not_called()
        self.assertFalse(self.done.exists())
        self.assertEqual(grpo.ckpt_steps(self.ckpt), [18, 36])

    def test_torn_pointer_recovers_only_a_previously_published_step(self):
        self.checkpoint(18)
        grpo.resume_step(self.ckpt, self.task, remember=True)
        (self.ckpt / "global_step_36/actor").mkdir(parents=True)
        self.pointer.write_text("")
        with self.assertRaisesRegex(RuntimeError, "settings"):
            grpo.resume_step(self.ckpt, dict(self.task, seed=self.task["seed"] + 1))
        self.assertEqual(self.pointer.read_text(), "")
        def finish(*args, **kwargs):
            self.assertEqual(grpo.latest_step(self.ckpt), 18)
            self.pointer.write_text("36")
            (self.val / "36.jsonl").write_text('{"score": 1}\n')
        self.run_child.side_effect = finish
        self.assertEqual(self.go()["exported_steps"], [18, 36])

    def sft_exports(self):
        self.task = next(t for t in self.config["tasks"] if t["kind"] == "sft" and len(t["sft"]["export_fracs"]) == 2)
        self.folder = self.runs / self.task["id"]
        self.done = self.folder / "COMPLETE.json"
        write_json(self.folder / "plan.json", {"total_steps": 4})
        write_json(self.folder / "ckpt/latest.json", {"step": 2})
        (self.folder / "steps.jsonl").write_text("".join(json.dumps({"step": i}) + "\n" for i in range(4)))
        name = self.task["name"]
        self.patch(models, "resolve", return_value="new-node")
        self.train = self.patch(tasks, "run_torchrun")
        for f in self.task["sft"]["export_fracs"]:
            out = self.models / (f"sft-{name}-" + ("final" if f == 1.0 else f"f{f}"))
            write_json(out / "EXPORT.json", {"run": name, "step": round(4 * f), "fraction": f,
                                              "spec": {**self.task["sft"], "name": name, "model": "old-node"}})
            write_json(out / "config.json", {})
            write_json(out / "model.safetensors.index.json", {"weight_map": {"test": "shard"}})
            (out / "shard").write_bytes(b"test")
        return self.models / f"sft-{name}-final"

    def test_final_sft_export_survives_kill_before_done(self):
        self.sft_exports()
        self.assertEqual(len(self.go()["exports"]), 2)
        self.train.assert_not_called()
        self.assertEqual(read_json(self.folder / "DONE.json")["steps"], 4)

    def test_incomplete_sft_export_preserves_checkpoint(self):
        final = self.sft_exports()
        (final / "shard").unlink()
        with self.assertRaisesRegex(RuntimeError, "incomplete SFT"):
            self.go()
        self.assertFalse(self.done.exists())
        self.assertTrue((self.folder / "ckpt/latest.json").is_file())

    def test_wrong_sft_setting_keeps_checkpoint(self):
        final = self.sft_exports()
        info = read_json(final / "EXPORT.json")
        info["spec"]["seed"] += 1
        write_json(final / "EXPORT.json", info)
        with self.assertRaisesRegex(RuntimeError, "incompatible"):
            self.go()
        self.assertFalse(self.done.exists())
        self.assertTrue((self.folder / "ckpt/latest.json").is_file())
