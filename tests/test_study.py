"""CPU tests of the experiment code. No model is downloaded: the SFT test builds a tiny random Llama in a temp folder,
the evaluation test replaces vLLM with gen.py's fake generator (TAILSFT_REBUTTAL_FAKE_GEN).
- removal rules and schedule (counts, ties, the same count for every rule), data order, warmup, exports
- SFT: loss normalization; stopped after step k and resumed = one uninterrupted run (weights and step log), per rule
- evaluation: stopped mid-way and resumed = uninterrupted; pass@k; grading timeout
- data building, study queue (every model-output task waits for the pilot), GRPO settings and checkpoint selection
- analysis: bootstrap, TOST, Holm, interpolation"""
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import fixture_exports as fixture  # noqa: E402
from tailsft_rebuttal import analysis, children, data, drop, evaluate, grader, grpo, initce, passk, study, tasks  # noqa: E402
from tailsft_rebuttal.resume import read_lines  # noqa: E402

try:
    import torch  # noqa: F401
    import transformers  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False
try:
    import math_verify  # noqa: F401
    HAVE_MV = True
except ImportError:
    HAVE_MV = False
ENV = dict(os.environ, PYTHONPATH=str(ROOT / "src"))


class DropTest(unittest.TestCase):
    def test_ramp_counts(self):
        S = 10390
        self.assertEqual(drop.n_drop(0, S, 0.5, "ramp", 16), 0)
        self.assertEqual(drop.n_drop(S - 1, S, 0.5, "ramp", 16), 8)
        self.assertEqual(drop.n_drop(S // 2, S, 0.5, "ramp", 16), 4)
        self.assertEqual(drop.n_drop(5, S, 0.125, "static", 16), 2)
        self.assertEqual(drop.n_drop(5, S, 0.0, "static", 16), 0)
        mean = np.mean([drop.n_drop(s, S, 0.5, "ramp", 16) for s in range(S)]) / 16
        self.assertAlmostEqual(mean, 0.25, places=2)   # the ramp leaves out a quarter of the examples overall

    def test_rules_pick_the_right_examples_and_the_same_count(self):
        cur = np.array([1.0, 0.5, 2.0, 0.5, 3.0, 0.1])
        base = np.array([2.0, 0.6, 2.1, 2.5, 3.0, 0.1])   # margins -1, -0.1, -0.1, -2, 0, 0
        k = drop.keep_mask("tail", cur, base, 2)
        self.assertEqual(np.flatnonzero(~k).tolist(), [0, 3])
        k = drop.keep_mask("current", cur, base, 2)
        self.assertEqual(np.flatnonzero(~k).tolist(), [1, 5])   # 0.1, then the first of the two 0.5 by position
        for rule in drop.RULES[1:]:
            self.assertEqual((~drop.keep_mask(rule, cur, base, 3, seed=1, micro_step=7)).sum(), 3)
        a = drop.keep_mask("random", cur, base, 3, seed=1, micro_step=7)
        self.assertTrue((a == drop.keep_mask("random", cur, base, 3, seed=1, micro_step=7)).all())
        self.assertTrue(drop.keep_mask("none", cur, base, 3).all())

    def test_ties_break_by_position(self):
        k = drop.keep_mask("tail", np.zeros(4), np.zeros(4), 2)
        self.assertEqual(np.flatnonzero(~k).tolist(), [0, 1])


class PlanTest(unittest.TestCase):
    def test_order_is_a_permutation_per_epoch(self):
        from tailsft_rebuttal.sft import Plan, export_steps, lr_at
        p = Plan(1000, world=8, seed=3)
        self.assertEqual((p.micro, p.accum, p.steps_per_epoch, p.total), (2, 4, 15, 30))
        seen = np.concatenate([p.selection_rows(s, m) for s in range(15) for m in range(4)])
        self.assertEqual(len(seen), 960); self.assertEqual(len(set(seen.tolist())), 960)
        q = Plan(1000, world=4, seed=3)
        self.assertEqual(q.micro, 4)
        self.assertTrue((q.selection_rows(17, 2) == p.selection_rows(17, 2)).all(), "order must not depend on the GPU count")
        self.assertEqual(lr_at(0, 1000, 3e-5, 0.03), 1e-6)
        self.assertEqual(lr_at(29, 1000, 3e-5, 0.03), 3e-5)
        self.assertEqual(export_steps(10390, [0.75, 1.0]), {7792: 0.75, 10390: 1.0})
        with self.assertRaises(ValueError):
            Plan(1000, world=3)


class PassKGraderTest(unittest.TestCase):
    def test_pass_at_k(self):
        self.assertAlmostEqual(passk.pass_at_k(16, 1, 1), 1 / 16)
        self.assertEqual(passk.pass_at_k(16, 0, 16), 0.0)
        self.assertEqual(passk.pass_at_k(16, 1, 16), 1.0)
        self.assertAlmostEqual(passk.pass_at_k(4, 2, 2), 1 - 1 / 6)
        rows = [{"pid": 0, "seed": 0, "correct": [True, False]}, {"pid": 1, "seed": 0, "correct": [False, False]},
                {"pid": 0, "seed": 1, "correct": [True, True]}, {"pid": 1, "seed": 1, "correct": [False, True]}]
        t = passk.table(rows, [1, 2])
        self.assertAlmostEqual(t["1"]["mean"], 50.0)
        self.assertAlmostEqual(t["2"]["mean"], 75.0)
        self.assertEqual(passk.per_problem(rows, 1), {0: 75.0, 1: 25.0})

    def test_parse_answer(self):
        self.assertEqual(grader.parse_answer("a \\boxed{1} then \\boxed{\\frac{1}{2}}"), "\\frac{1}{2}")
        self.assertEqual(grader.parse_answer("\\fbox{x+1}"), "x+1")
        self.assertIsNone(grader.parse_answer("no box"))
        self.assertIsNone(grader.parse_answer("\\boxed{unclosed"))
        self.assertEqual(grader.parse_answer("\\boxed {7}"), "7")

    @unittest.skipUnless(HAVE_MV, "math_verify not installed here")
    def test_is_correct_with_math_verify(self):
        self.assertTrue(grader.is_correct("\\frac{1}{2}", "so \\boxed{0.5}"))
        self.assertTrue(grader.is_correct("116", "\\boxed{116}"))
        self.assertFalse(grader.is_correct("116", "\\boxed{115}"))
        self.assertFalse(grader.is_correct("3", "no answer"))

    def test_grading_timeout_counts_as_wrong_and_continues(self):
        seen = []
        t0 = time.time()
        out = grader.grade_many([("7", "\\boxed{7}"), (grader.TEST_SLEEP, "x"), ("8", "\\boxed{8}")], processes=2, limit=3,
                                on_timeout=lambda i, p: seen.append(i))
        self.assertEqual(out, [True, False, True])
        self.assertEqual(seen, [1])
        self.assertLess(time.time() - t0, 60)


class DataTest(unittest.TestCase):
    def test_build_omi(self):
        rows = [{"problem": f"p{i}", "generated_solution": "s" * (i % 7), "expected_answer": "1",
                 "problem_source": ["augmented_math", "math", "augmented_gsm8k"][i % 3]} for i in range(3000)]
        rows.append({"problem": "MATH 500  problem", "generated_solution": "x", "expected_answer": "1", "problem_source": "math"})
        lengths = lambda ps, ss: [3000 if len(s) == 6 else 10 for s in ss]
        train, val, c = data.build_omi(rows, ["MATH 500 problem"], lengths, size=1000, val_fraction=0.05, seed=42)
        self.assertEqual(c["decontaminated"], 1)
        self.assertEqual(len(train) + len(val), 1000)
        self.assertEqual(len(val), 50)
        self.assertTrue(all(r["source"] in data.OMI_SOURCES and len(r["solution"]) != 6 for r in train + val))
        self.assertLessEqual(abs(c["train_math"] - c["train_augmented_math"]), 2)
        again = data.build_omi(rows, ["MATH 500 problem"], lengths, size=1000, val_fraction=0.05, seed=42)
        self.assertEqual([r["id"] for r in again[0]], [r["id"] for r in train])

    def test_build_grpo_and_eval_sets(self):
        rows = [{"problem": "a", "solution": "\\boxed{1}", "level": "Level 1"}, {"problem": "a ", "solution": "\\boxed{1}"},
                {"problem": "m5", "solution": "\\boxed{2}"}, {"problem": "c", "solution": "none"}] + \
               [{"problem": f"q{i}", "solution": f"\\boxed{{{i}}}"} for i in range(20)]
        tr, va, c = data.build_grpo(rows, ["m5"], n_val=5)
        self.assertEqual((c["math500"], c["duplicate"], c["no_gold"], len(tr), len(va)), (1, 1, 1, 16, 5))
        sets = data.eval_sets([{"problem": "x", "answer": "1", "level": 5}], [{"problem": "y", "answer": "2", "year": 2022}],
                              [{"messages": "[{'role': 'user', 'content': 'z\\n\\nPresent the answer in LaTex format: \\\\boxed{Your answer}'}]", "ground_truth": "3"}])
        self.assertTrue(sets["m500"][0]["user"].endswith("\n\nPresent the answer in LaTex format: \\boxed{Your answer}"))
        self.assertEqual(sets["omega"][0]["user"].count("Present the answer"), 1)

    def test_tokenize_examples_masks_prompt(self):
        class Tok:
            def __call__(self, texts, add_special_tokens=False):
                return {"input_ids": [[len(w) for w in t.split()] for t in texts]}

            def apply_chat_template(self, m, chat_template=None, tokenize=False, add_generation_prompt=True):
                assert "im_start" in chat_template
                return "<u> " + m[0]["content"] + " <a>"
        ids, off, pl = data.tokenize_examples(Tok(), [{"problem": "one two", "solution": "three"}])
        self.assertEqual(off.tolist(), [0, len(ids)])
        self.assertEqual(pl[0], len("<u> one two\n\nPresent the answer in LaTex format: \\boxed{Your answer} <a>".split()))


class StudyTest(unittest.TestCase):
    def test_queue(self):
        cfg = tasks.load_config(ROOT / "configs/experiment.json")
        ts = cfg["tasks"]
        by = {t["id"]: t for t in ts}

        def waits_for(t, target):
            return target in t.get("after", []) or any(waits_for(by[a], target) for a in t.get("after", []))
        for t in ts:
            if t["kind"] in ("sft", "eval", "grpo", "init_ce") and t["id"] != "pilot/eval-format":
                self.assertTrue(waits_for(t, "pilot/eval-format"), t["id"])
        kinds = [t["kind"] for t in ts]
        self.assertEqual(kinds.count("sft"), 16)
        self.assertEqual(kinds.count("grpo"), 9)
        tail = by["sft/tail-lr3e-05-s1"]["sft"]
        self.assertEqual((tail["rule"], tail["f"], tail["schedule"], tail["lr"], tail["epochs"], tail["batch"], tail["selection_batch"]),
                         ("tail", 0.5, "ramp", 3e-05, 2, 64, 16))
        self.assertEqual(by["sft/std-lr3e-05-s2"]["sft"]["export_fracs"], [0.75, 1.0])
        self.assertIn("eval/std-lr3e-05-s1@0.75/aime", by)
        self.assertEqual(by["eval/std-lr3e-05-s1/m500-T1.2"]["temperature"], 1.2)
        self.assertEqual(study.BENCHES["aime"]["n"], 32)
        self.assertEqual(ts[0]["id"], "prep/data")


class GrpoTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_paper_settings_and_selection(self):
        cfg = tasks.load_config(ROOT / "configs/experiment.json")
        t = next(x for x in cfg["tasks"] if x["kind"] == "grpo")
        o = grpo.overrides(t, "/m", Path("/d"), Path("/r"), 8)
        for want in ("algorithm.adv_estimator=grpo", "actor_rollout_ref.rollout.n=4", "actor_rollout_ref.actor.optim.lr=2e-05",
                     "data.train_batch_size=128", "actor_rollout_ref.actor.ppo_mini_batch_size=128", "data.max_response_length=4096",
                     "data.max_prompt_length=512", "trainer.total_epochs=3", "actor_rollout_ref.actor.use_kl_loss=False",
                     "algorithm.use_kl_in_reward=False", "actor_rollout_ref.rollout.temperature=1.0", "trainer.resume_mode=auto"):
            self.assertIn(want, o)
        val = self.tmp / "val"; val.mkdir()
        for step, scores in ((0, [1, 1]), (18, [0, 1]), (36, [1, 0]), (54, [0, 0])):
            (val / f"{step}.jsonl").write_text("".join(json.dumps({"score": s}) + "\n" for s in scores))
        means = grpo.val_means(val)
        self.assertEqual(means[0], 1.0)
        self.assertEqual(grpo.select(means, [18, 36, 54]), 18, "step 0 is the SFT start; ties go to the earlier step")
        row = grpo.parquet_rows([{"problem": "p", "answer": "3"}], "train")[0]
        self.assertEqual(row["reward_model"]["ground_truth"], "3")
        self.assertTrue(row["prompt"][0]["content"].endswith("\\boxed{Your answer}"))

    def test_thin_keeps_latest_and_exports_older(self):
        run = self.tmp / "run"; ck = run / "ckpt"
        for s in (18, 36, 54):
            (ck / f"global_step_{s}" / "actor").mkdir(parents=True)
            fixture.validation(run / f"val/{s}.jsonl", s)
        (ck / "latest_checkpointed_iteration.txt").write_text("54")
        calls = []

        def fake_merge(step_dir, out, py=None):
            calls.append(Path(step_dir).name); fixture.merge(step_dir, out)
        old, grpo.merge = grpo.merge, fake_merge
        try:
            grpo.thin(run, self.tmp / "models", "tail-s1", expected=fixture.plan())
            self.assertEqual(sorted(calls), ["global_step_18", "global_step_36"])
            self.assertEqual(grpo.ckpt_steps(ck), [54])
            grpo.thin(run, self.tmp / "models", "tail-s1", expected=fixture.plan(), keep_latest=False)
            self.assertEqual(grpo.exported_steps(self.tmp / "models", "tail-s1"), [18, 36, 54])
        finally:
            grpo.merge = old

    def test_reward_function_file_loads_by_path(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("r", ROOT / "src/tailsft_rebuttal/reward.py")
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        self.assertEqual(m.compute_score("math_lighteval", "x \\boxed{12}", "12"), 1.0)
        self.assertEqual(m.compute_score("math_lighteval", "x", "12"), 0.0)


class ChildrenTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_failure_stop_and_interrupt(self):
        with self.assertRaises(RuntimeError) as e:
            children.run([("bad", [sys.executable, "-c", "print('boom'); raise SystemExit(3)"], dict(os.environ))], self.tmp, poll=0.1)
        self.assertIn("boom", str(e.exception))
        code = "import sys,time,pathlib\nf=pathlib.Path(sys.argv[1])/'STOP'\nwhile not f.exists(): time.sleep(0.05)\nsys.exit(75)"
        (self.tmp / "STOP").unlink(missing_ok=True)
        p = self.tmp / "s.py"; p.write_text(code)
        import threading
        threading.Timer(0.5, lambda: (self.tmp / "STOP").write_text("SIGTERM")).start()
        with self.assertRaises(children.Interrupted):
            children.run([("w", [sys.executable, p, self.tmp], dict(os.environ))], self.tmp, poll=0.1)


def free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    return port


@unittest.skipUnless(HAVE_TORCH, "torch/transformers not installed here")
class SftTest(unittest.TestCase):
    """world size 1 on CPU (gloo, no FSDP); the same step, save and resume code as on the cluster."""

    @classmethod
    def setUpClass(cls):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        cls.tmp = Path(tempfile.mkdtemp())
        torch.manual_seed(0)
        cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                          num_key_value_heads=4, max_position_embeddings=128, tie_word_embeddings=False)
        LlamaForCausalLM(cfg).save_pretrained(cls.tmp / "base")
        rng = np.random.default_rng(0)
        lens = rng.integers(6, 20, size=160)
        ids = rng.integers(1, 64, size=int(lens.sum())).astype(np.int32)
        off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        plen = (lens // 3).astype(np.int32)
        d = cls.tmp / "omi"; d.mkdir()
        np.savez(d / "train_tok.npz", ids=ids, offsets=off, plen=plen)
        np.save(d / "train_init_ce.npy", rng.uniform(3, 5, size=160).astype(np.float32))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def spec(self, run, rule):
        s = {"epochs": 2, "batch": 8, "selection_batch": 4, "seq_len": 64, "lr": 1e-3, "warmup": 0.1, "weight_decay": 0.1,
             "betas": [0.9, 0.95], "eps": 1e-8, "clip": 1.0, "ckpt_minutes": 1000, "seed": 5, "rule": rule, "f": 0.5,
             "schedule": "ramp", "export_fracs": [0.75, 1.0], "name": run.name, "model": str(self.tmp / "base"),
             "data": str(self.tmp / "omi"), "export_dir": str(run / "models")}
        run.mkdir(parents=True)
        (run / "spec.json").write_text(json.dumps(s))
        return run / "spec.json"

    def launch(self, spec, stop_at=None):
        env = dict(ENV, RANK="0", WORLD_SIZE="1", LOCAL_RANK="0", MASTER_ADDR="127.0.0.1", MASTER_PORT=str(free_port()),
                   CUDA_VISIBLE_DEVICES="")
        if stop_at is not None:
            env["TAILSFT_REBUTTAL_TEST_STOP_AT"] = str(stop_at)
        return subprocess.run([sys.executable, "-m", "tailsft_rebuttal.sft", "--spec", str(spec)], env=env,
                              capture_output=True, text=True, timeout=600)

    def weights(self, folder):
        from safetensors.torch import load_file
        out = {}
        for f in sorted(Path(folder).glob("*.safetensors")):
            out.update(load_file(f))
        return out

    def steps(self, run):
        return [{k: v for k, v in r.items() if k != "at"} for r in read_lines(run / "steps.jsonl")]

    def test_resume_equals_uninterrupted(self):
        for rule in ("tail", "random"):
            whole, cut = self.tmp / f"whole-{rule}", self.tmp / f"cut-{rule}"
            r = self.launch(self.spec(whole, rule))
            self.assertEqual(r.returncode, 0, r.stderr[-3000:])
            spec = self.spec(cut, rule)
            r = self.launch(spec, stop_at=3)
            self.assertEqual(r.returncode, children.INTERRUPTED, r.stderr[-3000:])
            self.assertTrue((cut / "ckpt/latest.json").is_file())
            r = self.launch(spec)
            self.assertEqual(r.returncode, 0, r.stderr[-3000:])
            self.assertEqual(self.steps(cut), self.steps(whole))
            for name in (f"sft-{whole.name}-final", f"sft-{whole.name}-f0.75"):
                a = self.weights(whole / "models" / name)
                b = self.weights(cut / "models" / name.replace(whole.name, cut.name))
                self.assertEqual(sorted(a), sorted(b))
                for k in a:
                    self.assertTrue(bool((a[k] == b[k]).all()), f"{rule} {name} {k}")
            steps = self.steps(whole)
            self.assertEqual(len(steps), 40)                       # 160 rows / 8 per step x 2 epochs
            self.assertEqual(steps[0]["n_drop"], 0); self.assertEqual(steps[-1]["n_drop"], 2)
            for s in steps:
                for sel in s["sel"]:
                    self.assertEqual(len(sel["keep"]) - sum(sel["keep"]), s["n_drop"])
            self.assertTrue((whole / "models" / f"sft-{whole.name}-final" / "chat_template.jinja").is_file())

    def test_loss_is_token_mean_over_kept_examples(self):
        import torch
        from transformers import AutoModelForCausalLM
        from tailsft_rebuttal.data import Examples
        from tailsft_rebuttal.sft import Plan
        run = self.tmp / "norm"
        r = self.launch(self.spec(run, "none"), stop_at=1)
        self.assertEqual(r.returncode, children.INTERRUPTED, r.stderr[-3000:])
        step0 = self.steps(run)[0]
        ex = Examples(self.tmp / "omi")
        plan = Plan(len(ex), world=1, selection=4, batch=8, epochs=2, seed=5)
        model = AutoModelForCausalLM.from_pretrained(self.tmp / "base", local_files_only=True)
        tot, n = 0.0, 0
        for m in range(plan.accum):
            inp, lab, att = initce.collate([ex.get(int(i)) for i in plan.selection_rows(0, m)], 0)
            with torch.no_grad():
                s, c = initce.example_ce(model(input_ids=inp, attention_mask=att).logits, lab)
            tot += float(s.sum()); n += int(c.sum())
        self.assertAlmostEqual(step0["loss_all"], tot / n, places=4)
        self.assertAlmostEqual(step0["loss_kept"], tot / n, places=4)

    def test_example_ce_matches_manual(self):
        import torch
        logits = torch.randn(2, 5, 7)
        lab = torch.tensor([[-100, -100, 3, 4, 1], [-100, 2, 2, -100, -100]])
        s, c = initce.example_ce(logits, lab)
        lp = logits.log_softmax(-1)
        want0 = -(lp[0, 1, 3] + lp[0, 2, 4] + lp[0, 3, 1])
        self.assertAlmostEqual(float(s[0]), float(want0), places=5)
        self.assertEqual(c.tolist(), [3, 2])
        self.assertEqual(initce.batches({0: 10, 1: 5, 2: 10, 3: 3}, [0, 1, 2, 3], 20), [[3, 1], [0, 2]])


class EvalTest(unittest.TestCase):
    """The evaluation task with the fake generator: stopped twice and resumed = uninterrupted."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def make_work(self, name):
        work = self.tmp / name
        (work / "data/eval").mkdir(parents=True)
        rows = [{"pid": i, "user": f"problem {i}\n\n{data.prompts.INSTRUCTION}", "gold": str(i % 3), "level": 5 if i % 2 else 3}
                for i in range(40)]
        (work / "data/eval/m500.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        fixture.exported_model(work / "models" / "sft-x-final")
        cfg = {"tasks": [{"id": "eval/x/m500", "kind": "eval", "model": "sft:x", "bench": "m500", "rows": 120}]}
        (work / "cfg.json").write_text(json.dumps(cfg))
        return work

    def worker(self, work, **extra):
        env = dict(ENV, TAILSFT_REBUTTAL_FAKE_GEN="1", CUDA_VISIBLE_DEVICES="0,1", TAILSFT_REBUTTAL_CODE="t",
                   TAILSFT_REBUTTAL_WAIT_SECONDS="0.2", **extra)
        return subprocess.Popen([sys.executable, "-m", "tailsft_rebuttal", "--work", str(work), "--config", str(work / "cfg.json"),
                                 "worker", "--wait"], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    def scored(self, work):
        rows = read_lines(work / "runs/eval/x/m500/scored/sft-x-final.jsonl")
        return sorted(json.dumps({k: r[k] for k in ("pid", "seed", "texts", "correct")}, sort_keys=True) for r in rows)

    def test_resume_equals_uninterrupted(self):
        whole = self.make_work("whole")
        p = self.worker(whole); out = p.communicate(timeout=300)[0]
        self.assertEqual(p.returncode, 0, out)
        summ = json.loads((whole / "runs/eval/x/m500/summary.json").read_text())["models"]["sft-x-final"]
        self.assertEqual(summ["tables"]["all"]["n_problems"], 40)
        self.assertEqual(summ["tables"]["L5"]["n_problems"], 20)
        self.assertAlmostEqual(summ["boxed_rate"], 1.0)
        cut = self.make_work("cut")
        for _ in range(2):
            p = self.worker(cut, TAILSFT_REBUTTAL_FAKE_GEN_SLEEP="0.5", TAILSFT_REBUTTAL_GEN_CHUNK="4")
            time.sleep(3)
            p.send_signal(signal.SIGTERM)
            p.communicate(timeout=120)
        self.assertFalse((cut / "runs/eval/x/m500/COMPLETE.json").exists(), "stopped too late to test a resume")
        p = self.worker(cut); out = p.communicate(timeout=300)[0]
        self.assertEqual(p.returncode, 0, out)
        self.assertEqual(self.scored(cut), self.scored(whole))
        self.assertFalse(list((cut / "runs/.failures").glob("*.json")), "a stop must not count as a failure")
        prog = json.loads((cut / "runs/eval/x/m500/progress.json").read_text())
        self.assertGreaterEqual(prog["starts"], 2)


class AnalysisTest(unittest.TestCase):
    def test_bootstrap_tost_holm_interp(self):
        rng = np.random.default_rng(0)
        def run(shift):
            return [("m500", {p: float(x) for p, x in enumerate(rng.uniform(0, 100, 50) * 0 + 50 + shift)}),
                    ("aime", {p: 30.0 + shift for p in range(40)})]
        a = [run(0.0) for _ in range(3)]
        b = [run(0.0) for _ in range(3)]
        r = analysis.summarize_diff(*analysis.boot_diff(a, b, B=500), margin=1.5)
        self.assertTrue(r["equivalent"]); self.assertAlmostEqual(r["diff"], 0.0)
        c = [run(5.0) for _ in range(3)]
        r = analysis.summarize_diff(*analysis.boot_diff(c, b, B=500), margin=1.5)
        self.assertFalse(r["equivalent"]); self.assertLess(r["p_greater"], 0.05); self.assertAlmostEqual(r["diff"], 5.0)
        self.assertEqual(analysis.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        self.assertAlmostEqual(analysis.interp_at([10, 20, 30], [1, 2, 4], 25), 3.0)
        self.assertIsNone(analysis.interp_at([10, 20], [1, 2], 5))

    def test_report_on_empty_work(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            cfg = tasks.load_config(ROOT / "configs/experiment.json")
            text = analysis.report(tmp, tmp / "runs", cfg, "status")
            self.assertIn("preregistered tests", text)
            self.assertNotIn("\\begin{tabular}", text)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
