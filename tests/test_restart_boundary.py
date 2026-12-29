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
import fixture_exports as fixture  # noqa: E402
from tailsft_rebuttal import children, export, grpo, models, tasks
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
        self.task["grpo"]["save_freq"] = 36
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
        fixture.exported_model(self.models / f"sft-{self.task['init']}-final")
        self.run_child = self.patch(children, "run")
        self.patch(children, "gpu_ids", return_value=["0"])
        self.patch(grpo.subprocess, "run")
        self.patch(grpo, "merge", side_effect=fixture.merge)
        self.patch(grpo, "expected_validation", return_value=fixture.plan())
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
        fixture.validation(self.val / f"{n}.jsonl", n)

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
        fixture.validation(self.val / "36.jsonl", 36)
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

    def test_valid_lines_alone_do_not_make_a_full_validation_set(self):
        self.checkpoint(36)
        for count, prompt, step in [(0, "p", 36), (3, "p", 36), (5, "p", 36), (4, "x", 36), (4, "p", 18)]:
            with self.subTest(count=count, prompt=prompt, step=step):
                fixture.validation(self.val / "36.jsonl", step, count, prompt)
                with self.assertRaisesRegex(RuntimeError, "incomplete validation"):
                    self.go()
                self.assertNotIn(36, grpo.val_means(self.val, expected=fixture.plan()))
                self.assertTrue((self.ckpt / "global_step_36/actor").is_dir())
                self.assertFalse(self.done.exists())
                self.assertFalse(self.marker.exists())
        fixture.validation(self.val / "36.jsonl", 36)
        self.go()
        self.run_child.assert_not_called()
        self.assertTrue(tasks.is_done(self.runs, self.task))
        fixture.validation(self.val / "36.jsonl", 36, 3)
        self.assertFalse(tasks.is_done(self.runs, self.task))

    def test_filter_length_cap_and_prompt_multiplicity(self):
        tokenizer = mock.Mock()
        def encode(row, *, add_generation_prompt, tokenize, return_dict):
            self.assertTrue(add_generation_prompt and tokenize)
            self.assertFalse(return_dict)
            return row

        tokenizer.apply_chat_template.side_effect = encode
        tokenizer.decode.side_effect = lambda ids, skip_special_tokens: "".join(ids)
        plan = grpo.validation_plan([["p"], ["a", "b"], ["a", "b", "c"]], tokenizer, {"n": 2, "prompt_len": 2})
        self.assertEqual((plan["rows"], plan["before_filter"]), (4, 3))
        f = self.val / "18.jsonl"
        fixture.validation(f, 18, 4, "p")
        with self.assertRaisesRegex(RuntimeError, "incomplete validation"):
            grpo.val_means(self.val, strict=True, expected=plan)
        f.write_text(f.read_text().replace('"input": "p"', '"input": "ab"', 2))
        self.assertEqual(grpo.val_means(self.val, strict=True, expected=plan), {18: 1.0})

    def test_bad_intermediate_validation_spares_every_checkpoint(self):
        self.checkpoint(18)
        self.checkpoint(36)
        fixture.validation(self.val / "18.jsonl", 18, 1)
        with self.assertRaisesRegex(RuntimeError, "incomplete validation"):
            self.go()
        self.assertEqual(grpo.ckpt_steps(self.ckpt), [18, 36])
        with self.assertRaisesRegex(RuntimeError, "incomplete validation"):
            grpo.thin(self.folder, self.models, "test", expected=fixture.plan())
        self.assertEqual(grpo.ckpt_steps(self.ckpt), [18, 36])

    def test_export_marker_with_missing_weight_spares_all_sources(self):
        self.checkpoint(18)
        self.checkpoint(36)
        name = self.task["id"].split("/", 1)[1]
        out = self.models / f"grpo-{name}-u36"
        for fault in ("missing", "short", "wrong-step", "bad-json", "bad-map"):
            with self.subTest(fault=fault):
                fixture.merge(self.ckpt / "global_step_36", out)
                shard = out / "shard2.safetensors"
                if fault == "missing":
                    shard.unlink()
                elif fault == "short":
                    shard.write_bytes(shard.read_bytes()[:-1])
                elif fault == "wrong-step":
                    write_json(out / "EXPORT.json", {"from": "global_step_18"})
                elif fault == "bad-json":
                    (out / "EXPORT.json").write_text("{")
                else:
                    write_json(out / "model.safetensors.index.json", {"weight_map": {"z": "shard.safetensors"}})
                with self.assertRaisesRegex(RuntimeError, "missing GRPO export"):
                    self.go()
                self.assertEqual(grpo.ckpt_steps(self.ckpt), [18, 36])
                self.assertFalse(self.done.exists())
                self.assertFalse(self.marker.exists())
        fixture.merge(self.ckpt / "global_step_36", out)
        self.go()
        self.assertTrue(tasks.is_done(self.runs, self.task))
        shard.unlink()
        self.assertFalse(tasks.is_done(self.runs, self.task))
        self.assertNotIn(36, grpo.exported_steps(self.models, name))

    def test_single_weight_and_broken_completion_marker(self):
        out = self.models / "single"
        fixture.exported_model(out)
        self.assertTrue(export.valid_export(out))
        (out / "model.safetensors").unlink()
        self.assertFalse(export.valid_export(out))
        for body in ("{", "{}", "null", "[]", '{"at":1,"result":{"last_step":36}}'):
            self.done.write_text(body)
            self.assertFalse(tasks.is_done(self.runs, self.task))

    def test_missing_scheduled_step_is_not_silently_dropped(self):
        self.task["grpo"]["save_freq"] = 18
        self.checkpoint(36)
        with self.assertRaisesRegex(RuntimeError, "missing or inconsistent"):
            self.go()
        self.assertEqual(grpo.ckpt_steps(self.ckpt), [36])

    def test_validation_changed_during_merge_keeps_source(self):
        self.checkpoint(36)

        def cut_file(src, out):
            fixture.merge(src, out)
            fixture.validation(self.val / "36.jsonl", 36, 3)

        with mock.patch.object(grpo, "merge", side_effect=cut_file):
            with self.assertRaisesRegex(RuntimeError, "incomplete validation"):
                self.go()
        self.assertEqual(grpo.ckpt_steps(self.ckpt), [36])
        self.assertFalse(self.done.exists())

    def test_stale_completion_without_a_pointer_does_not_start_from_zero(self):
        write_json(self.done, {"at": 1, "result": {"last_step": 36}})
        self.assertFalse(tasks.is_done(self.runs, self.task))
        with self.assertRaisesRegex(RuntimeError, "checkpoint pointer"):
            self.go()
        self.run_child.assert_not_called()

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
            fixture.validation(self.val / "36.jsonl", 36)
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
            fixture.exported_model(out, {"run": name, "step": round(4 * f), "fraction": f,
                                              "spec": {**self.task["sft"], "name": name, "model": "old-node"}}, indexed=True)
        return self.models / f"sft-{name}-final"

    def test_final_sft_export_survives_kill_before_done(self):
        self.sft_exports()
        self.assertEqual(len(self.go()["exports"]), 2)
        self.train.assert_not_called()
        self.assertEqual(read_json(self.folder / "DONE.json")["steps"], 4)

    def test_incomplete_sft_export_preserves_checkpoint(self):
        final = self.sft_exports()
        (final / "shard.safetensors").unlink()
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
