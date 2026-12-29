"""CPU-only faults at lease, checkpoint, reward and score publication boundaries."""
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import fixture_exports as fixture
from tailsft_rebuttal import checkpoints as ck, children, evaluate, gen, grpo, h100_ops as ops
from tailsft_rebuttal import lease, operations, resume, tasks, verl_entry


class Resilience(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.folder = self.work / "runs/grpo/t"
        self.root = self.folder / "ckpt"
        self.root.mkdir(parents=True)
        self.task = dict(id="grpo/t", kind="grpo", init="x", seed=1, grpo={"save_freq": 18})

    def state(self, step):
        name = f"step_{step:07d}"
        folder = self.root / name
        folder.mkdir()
        (folder / ".metadata").write_bytes(b"meta")
        (folder / "rank.distcp").write_bytes(b"full")
        resume.append(self.folder / "steps.jsonl", [{"step": step - 1, "loss_all": 1}])
        ck.publish_sft(self.root, ck.sft_record(self.root, name, step, {"seed": 1}))
        return folder

    def test_sft_two_generations_and_same_size_corruption(self):
        a, b, c = self.state(1), self.state(2), self.state(3)
        self.assertFalse(a.exists())
        (c / "rank.distcp").write_bytes(b"oops")
        self.assertEqual(ck.choose_sft(self.root, {"seed": 1, "model": "/new"})["step"], 2)
        self.assertEqual(resume.read_json(self.root / "latest.json")["step"], 2)
        (b / ".metadata").unlink()
        with self.assertRaisesRegex(RuntimeError, "no verified"):
            ck.choose_sft(self.root, {"seed": 1})
        self.assertTrue(c.is_dir())

    def test_sft_setting_and_journal_are_verified(self):
        self.state(1)
        self.state(2)
        with self.assertRaisesRegex(RuntimeError, "settings"):
            ck.choose_sft(self.root, {"seed": 3})
        path = self.folder / "steps.jsonl"
        path.write_bytes(path.read_bytes().replace(b'"loss_all": 1, "step": 1', b'"loss_all": 2, "step": 1'))
        self.assertEqual(ck.choose_sft(self.root, {"seed": 1})["step"], 1)

    def test_lost_lease_never_publishes(self):
        self.state(1)
        with mock.patch.object(lease, "check", side_effect=lease.LeaseLost("lost")):
            with self.assertRaises(lease.LeaseLost):
                self.state(2)
        self.assertEqual(resume.read_json(self.root / "latest.json")["step"], 1)

    def test_grpo_two_verified_generations_and_rollback(self):
        models = self.work / "models"
        for step in (18, 36, 54):
            fixture.checkpoint(self.folder, step, world=2)
            grpo.resume_step(self.root, self.task, remember=True)
        with mock.patch.object(grpo, "merge", side_effect=fixture.merge):
            grpo.thin(self.folder, models, "t", expected=fixture.plan())
        self.assertEqual(grpo.ckpt_steps(self.root), [36, 54])
        bad = self.root / "global_step_54/actor/optim_world_size_2_rank_1.pt"
        bad.write_bytes(b"fault")
        self.assertEqual(grpo.resume_step(self.root, self.task), 36)
        self.assertEqual(grpo.latest_step(self.root), 36)
        (self.root / "global_step_36/data.pt").unlink()
        with self.assertRaisesRegex(RuntimeError, "damaged"):
            grpo.resume_step(self.root, self.task)

    def test_grpo_missing_rank_cannot_be_published(self):
        fixture.checkpoint(self.folder, 18, world=2)
        (self.root / "global_step_18/actor/extra_state_world_size_2_rank_1.pt").unlink()
        with self.assertRaises(RuntimeError):
            grpo.resume_step(self.root, self.task, remember=True)
        self.assertFalse((self.root / "published.json").exists())

    def test_torn_generation_record_does_not_trust_newest_shards(self):
        for step in (18, 36):
            fixture.checkpoint(self.folder, step)
            grpo.resume_step(self.root, self.task, remember=True)
        (self.root / "published.json").write_text("{")
        self.assertEqual(grpo.resume_step(self.root, self.task), 18)
        models = self.work / "models"
        fixture.merge(self.root / "global_step_36", models / "grpo-t-u36")
        grpo.isolate_replay(self.folder, models, "t", 18)
        self.assertEqual(grpo.ckpt_steps(self.root), [18])
        self.assertFalse(grpo.exported_steps(models, "t"))
        self.assertTrue(list(self.folder.glob("rejected/*/ckpt/global_step_36/data.pt")))
        self.assertTrue(list(self.folder.glob("rejected/*/val/36.jsonl")))
        self.assertTrue(list(self.folder.glob("rejected/*/train-rewards/36.json")))

    def test_evaluation_rejects_a_complete_line_removed_after_publication(self):
        from tailsft_rebuttal import analysis, grader
        t = dict(id="eval/test", kind="eval", bench="pilot", model="pilot")
        folder = self.work / "runs" / t["id"]
        files = folder / "scored/pilot.jsonl"
        resume.append(files, [{"pid": 1}, {"pid": 2}])
        result = {"pilot": {"samples": 2 * evaluate.sampling(t)["n"]}}
        resume.write_json(folder / "summary.json", dict(task=t, models=result, sampling=evaluate.sampling(t),
                                                      rows_per_model=2, grader=grader.version(),
                                                      files={"pilot": ck.file_id(files)}))
        resume.write_json(folder / "COMPLETE.json", dict(result=result, at=1))
        self.assertTrue(tasks.is_done(self.work / "runs", t))
        files.write_bytes(files.read_bytes().splitlines(keepends=True)[0])
        self.assertFalse(tasks.is_done(self.work / "runs", t))
        self.assertIsNone(analysis.scored(self.work / "runs", t["id"]))

    def test_eval_reshard_runs_only_missing_rows_and_reuses_scores(self):
        from tailsft_rebuttal import analysis, data
        t = dict(id="eval/test", kind="eval", bench="pilot", model="pilot")
        probs = [{"pid": i, "user": "u", "gold": "1"} for i in (1, 2, 3)]
        rows = [dict(pid=p["pid"], user="u", seed=0) for p in probs]
        runs = self.work / "runs"
        folder = runs / t["id"]
        signature = evaluate.setting("pilot", self.work, rows, evaluate.sampling(t))
        first = dict(pid=1, seed=0, setting=signature, texts=["a"], finish=["stop"], ntok=[1])
        resume.append(folder / "gen/pilot/shard-7.jsonl", [first, dict(first, pid=2, texts=[])])

        def generate(jobs, folder, **kwargs):
            spec = resume.read_json(folder / "spec-pilot.json")
            self.assertEqual([r["pid"] for r in spec["rows"]], [2, 3])
            resume.append(folder / "gen/pilot/shard-0.jsonl", [dict(first, pid=r["pid"]) for r in spec["rows"]])

        with mock.patch.object(data, "prompts_changed", return_value=False), \
                mock.patch.object(evaluate, "problems", return_value=probs), \
                mock.patch.object(evaluate, "resolve_models", return_value=[("pilot", str(self.work))]), \
                mock.patch.object(children, "gpu_ids", return_value=["0"]), \
                mock.patch.object(children, "run", side_effect=generate) as generated, \
                mock.patch.object(evaluate, "grade_many", return_value=[True] * 3) as grades, \
                mock.patch.object(evaluate, "parse_answer", return_value="1"):
            tasks.run(runs, t, "one")
            self.assertTrue(tasks.is_done(runs, t))
            tasks.run(runs, t, "two")
            self.assertEqual((generated.call_count, grades.call_count), (1, 1))
        self.assertEqual(len(analysis.scored(runs, t["id"])["pilot"]), 3)

    def test_driver_entry_registers_the_custom_runner_and_restores_verl(self):
        called = []
        class Trainer:
            def fit(self):
                called.append("fit")
        class Runner:
            def run(self, config):
                ppo.RayPPOTrainer().fit()

        def launch(config, task_runner_class):
            self.assertIsNot(task_runner_class, Runner)
            task_runner_class().run(config)
        ppo = NS(TaskRunner=Runner, RayPPOTrainer=Trainer, __file__="/lib/verl/trainer/main_ppo.py", run_ppo=launch)
        modules = {"hydra": NS(main=lambda **kw: lambda func: lambda: func({})),
                   "ray": NS(remote=lambda num_cpus: lambda runner: runner),
                   "verl.trainer": NS(main_ppo=ppo), "verl.utils": NS(tracking=NS())}
        with mock.patch.dict(sys.modules, modules), mock.patch.object(
                verl_entry, "fit", side_effect=lambda trainer, tracking, original: original()) as bridge:
            verl_entry.main()
        bridge.assert_called_once()
        self.assertEqual(called, ["fit"])
        self.assertIs(ppo.RayPPOTrainer, Trainer)

    def test_changed_value_during_merge_preserves_source(self):
        fixture.checkpoint(self.folder, 18)
        def swap(src, out):
            fixture.merge(src, out)
            file = self.folder / "val/18.jsonl"
            file.write_text(file.read_text().replace('"score": 1', '"score": 0'))
        with mock.patch.object(grpo, "merge", side_effect=swap), self.assertRaisesRegex(RuntimeError, "changed"):
            grpo.thin(self.folder, self.work / "models", "t", expected=fixture.plan(), keep_latest=False)
        self.assertEqual(grpo.ckpt_steps(self.root), [18])

    def test_train_and_heldout_are_not_interchangeable(self):
        fixture.checkpoint(self.folder, 36)
        curve = grpo.rewards(self.folder, {18: 1, 36: 0.75}, 36)
        self.assertEqual((curve["train_reward"]["36"], curve["heldout_reward"]["36"]), (0.25, 0.75))
        with self.assertRaisesRegex(RuntimeError, "heldout"):
            grpo.rewards(self.folder, {36: 0.75}, 36)
        (self.folder / "train-rewards/18.json").unlink()
        with self.assertRaisesRegex(RuntimeError, "train"):
            grpo.rewards(self.folder, {18: 1, 36: 0.75}, 36)

    def test_verl_emergency_save_after_flushed_training_reward(self):
        fp = (self.folder / "log").open("w")
        self.addCleanup(fp.close)

        class Logger:
            def log(self, data, step):
                self.fp.write(json.dumps(data))

        logger = NS(FileLogger=Logger)
        saved = []

        def checkpoint():
            self.assertTrue((self.folder / "log").stat().st_size)
            self.assertEqual(resume.read_json(self.folder / "train-rewards/5.json")["mean"], .25)
            saved.append(True)

        trainer = NS(total_training_steps=36, _save_checkpoint=checkpoint,
                     config=NS(trainer=NS(default_local_dir=str(self.root), save_freq=18)))

        def original_fit():
            log = logger.FileLogger()
            log.fp = fp
            log.log({"val": 1}, 0)
            self.assertFalse(saved)
            children.stop_file(self.folder).write_text("SIGTERM")
            log.log({"training/global_step": 5, "critic/rewards/mean": .25}, 5)
            self.fail("ran past stop")

        verl_entry.fit(trainer, logger, original_fit)
        self.assertIs(logger.FileLogger, Logger)
        self.assertIs(trainer._save_checkpoint, checkpoint)
        self.assertEqual(saved, [True])
        self.assertTrue(grpo.resume_only(self.root, 5))

    def test_verl_scheduled_save_once_and_dynamic_only_is_not_exported(self):
        save = mock.Mock()
        trainer = NS(total_training_steps=36, config=NS(trainer=NS(default_local_dir=str(self.root), save_freq=18)))
        b = verl_entry.Boundary(trainer, save)
        with mock.patch.dict(os.environ, {"TAILSFT_REBUTTAL_SAVE_SECONDS": "0"}):
            b.logged({"training/global_step": 5, "critic/rewards/mean": 0}, 5)
        b.request()
        b.logged({"training/global_step": 18, "critic/rewards/mean": 1}, 18)
        self.assertEqual(save.call_count, 2)
        self.assertFalse(grpo.resume_only(self.root, 18))
        for step in (5, 18):
            fixture.checkpoint(self.folder, step)
        (self.folder / "val/5.jsonl").unlink()
        with mock.patch.object(grpo, "merge", side_effect=fixture.merge):
            self.assertEqual(grpo.thin(self.folder, self.work / "models", "t", expected=fixture.plan(),
                                       keep_latest=False), [18])
        self.assertEqual(grpo.exported_steps(self.work / "models", "t"), [18])

    def test_grading_signal_and_only_unfinished_groups_repeat(self):
        gens = [dict(pid=i, seed=1, texts=["x"] * 16, ntok=[1] * 16, finish=["stop"] * 16) for i in range(33)]
        def grade(pairs, **kwargs):
            signal.raise_signal(signal.SIGUSR1)
            return [True] * len(pairs)
        gold = {i: "x" for i in range(33)}
        with mock.patch.object(evaluate, "grade_many", side_effect=grade):
            with self.assertRaises(resume.Interrupted):
                evaluate.score_rows(self.folder, "m", gens, gold, 16, lambda **kw: None)
        self.assertEqual(len(resume.read_lines(self.folder / "scored/m.pending")), 32)
        with mock.patch.object(evaluate, "grade_many", return_value=[False] * 16) as remaining:
            scored = evaluate.score_rows(self.folder, "m", gens, gold, 16, lambda **kw: None)
        self.assertEqual(len(remaining.call_args.args[0]), 16)
        self.assertEqual(len(scored), 33)
        self.assertFalse((self.folder / "scored/m.pending").exists())
        self.assertFalse(scored[-1]["correct"][0])

    def test_invalid_groups_and_torn_unicode_do_not_count(self):
        path = self.folder / "m/shard-0.jsonl"
        row = dict(pid=1, seed=1, texts=["x"], finish=["stop"], ntok=[1], setting="s")
        resume.append(path, [row, dict(row, pid=2, ntok=[])])
        with path.open("ab") as fp:
            fp.write(b'{"text":"\xeb')
        self.assertEqual(evaluate.saved(self.folder, "m", "s", n=1), [row])
        self.assertEqual(gen.todo([row], [row], "s", n=2), [row])

    def test_queue_deadline_and_other_node_retry(self):
        runs = self.work / "runs"
        queue = [dict(self.task, id=k) for k in ("large", "small", "retry")]
        for t, n in zip(queue, (100, 2, 3)):
            resume.write_json(runs / t["id"] / "progress.json",
                              dict(done=1, total=n, done_at_starts=[0], updated=10, last_start=0))
        leases = NS(failure_count=lambda k: int(k == "retry"))
        self.assertEqual([t["id"] for t in operations.ordered(runs, queue, {}, leases, 30)],
                         ["retry", "small", "large"])
        with mock.patch.dict(os.environ, {"TAILSFT_REBUTTAL_SAVE_SECONDS": "8"}):
            self.assertLessEqual(resume.save_seconds(), 8)

    def test_stop_is_not_failure_and_invalid_completion_on_dashboard(self):
        runs = self.work / "runs"
        with mock.patch.object(children, "gpu_ids", return_value=["0"]):
            with self.assertRaises(resume.Interrupted), operations.track(runs, self.task, "abc"):
                operations.observe({"done": 2, "total": 3})
                raise resume.Interrupted("SIGTERM")
        attempt = resume.read_json(next(self.work.glob(".h100-ops/attempts/*/*/*.json")))
        self.assertEqual((attempt["state"], attempt["cause"], attempt["saved_step"]),
                         ("stopped", "termination_signal", 2))
        resume.write_json(self.folder / "COMPLETE.json", {})
        operations.publish(runs, [dict(id="grpo/t", state="CAN START", stuck=False)])
        self.assertIn("issues=1", ops.summary(self.work))
