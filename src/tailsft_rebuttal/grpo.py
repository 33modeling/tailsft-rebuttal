"""GRPO after SFT with verl (pinned in requirements-h100.txt), the paper's math configuration
(arXiv 2608.25756, Appendix D.2, D.2.1, Table 25): MATH-lighteval minus MATH-500 (11,396 / 600), prompt <= 512,
response <= 4096, 3 epochs, group n = 4 at temperature 1.0, actor learning rate 2e-5, batch 128 prompts, mini-batch
128, no KL (no reference model), 8-way data parallel; the reported checkpoint is the one with the highest mean
validation reward over the sampled group ("mean-best"). Not given in the paper and kept at verl defaults: clip 0.2,
token-mean loss, actor weight decay 0.01, no warmup, validation group n = 4 at temperature 1.0 (as in training).

Attention is sdpa: verl's default is flash_attention_2, and its padding removal imports flash_attn on CUDA too; that
package is not installed. Without padding removal every row fills prompt_len + response_len positions, so the forward
passes use a fixed number of rows per GPU (micro_batch_per_gpu); verl's dynamic batches count only real tokens and
would put about 32 padded rows into one pass.

Saves: verl saves a full checkpoint every `save_freq` steps and resumes from the latest one (resume_mode auto).
While verl runs, this task turns every checkpoint older than the latest into a bf16 Hugging Face folder
($WORK/models/grpo-<run>-u<step>, verl.model_merger) and deletes its optimizer shards, so disk use stays at about
two checkpoints. Validation generations per step go to val/<step>.jsonl (verl validation_data_dir); the selected step
is read from them. verl's file logger truncates its file on every start, so each start writes its own log."""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import children, lease, prompts
from .resume import read_json, write_json

REPO = Path(__file__).resolve().parents[2]
SELECT_FROM_STEP = 1   # step 0 (validation before training) is the SFT start, not an exported checkpoint


def parquet_rows(rows, split):
    return [{"data_source": "math_lighteval", "prompt": [{"role": "user", "content": prompts.user_message(r["problem"])}],
             "ability": "math", "reward_model": {"style": "rule", "ground_truth": r["answer"]},
             "extra_info": {"split": split, "index": i, "level": r.get("level"), "type": r.get("type")}}
            for i, r in enumerate(rows)]


def write_parquet(rows, path):
    import pandas as pd
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    pd.DataFrame(rows).to_parquet(tmp)
    os.replace(tmp, path)


def overrides(task, model, data_dir, run_dir, gpus):
    g = task["grpo"]
    return [
        "algorithm.adv_estimator=grpo", "algorithm.use_kl_in_reward=False", "algorithm.norm_adv_by_std_in_grpo=True",
        f"data.train_files={data_dir / 'train.parquet'}", f"data.val_files={data_dir / 'val.parquet'}",
        f"data.train_batch_size={g['batch']}", f"data.max_prompt_length={g['prompt_len']}",
        f"data.max_response_length={g['response_len']}", "data.filter_overlong_prompts=True", "data.truncation=error",
        "data.shuffle=True", f"data.seed={task['seed']}",
        f"actor_rollout_ref.model.path={model}", "actor_rollout_ref.model.enable_gradient_checkpointing=True",
        "actor_rollout_ref.model.use_remove_padding=False",
        "+actor_rollout_ref.model.override_config.attn_implementation=sdpa",
        f"actor_rollout_ref.actor.optim.lr={g['lr']}", f"actor_rollout_ref.actor.ppo_mini_batch_size={g['mini_batch']}",
        "actor_rollout_ref.actor.use_dynamic_bsz=False",
        f"actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu={g['micro_batch_per_gpu']}",
        "actor_rollout_ref.actor.use_kl_loss=False", "actor_rollout_ref.actor.entropy_coeff=0",
        "actor_rollout_ref.actor.loss_agg_mode=token-mean", "actor_rollout_ref.actor.ppo_epochs=1",
        "actor_rollout_ref.actor.fsdp_config.param_offload=False", "actor_rollout_ref.actor.fsdp_config.optimizer_offload=False",
        "actor_rollout_ref.rollout.name=vllm", "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
        f"actor_rollout_ref.rollout.n={g['n']}", "actor_rollout_ref.rollout.temperature=1.0", "actor_rollout_ref.rollout.top_p=1.0",
        "actor_rollout_ref.rollout.gpu_memory_utilization=0.6", "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False",
        f"actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu={g['micro_batch_per_gpu']}",
        f"actor_rollout_ref.rollout.val_kwargs.n={g['n']}", "actor_rollout_ref.rollout.val_kwargs.temperature=1.0",
        "actor_rollout_ref.rollout.val_kwargs.top_p=1.0", "actor_rollout_ref.rollout.val_kwargs.do_sample=True",
        f"custom_reward_function.path={REPO / 'src' / 'tailsft_rebuttal' / 'reward.py'}", "custom_reward_function.name=compute_score",
        f"trainer.n_gpus_per_node={gpus}", "trainer.nnodes=1", f"trainer.total_epochs={g['epochs']}",
        f"trainer.save_freq={g['save_freq']}", f"trainer.test_freq={g['save_freq']}", "trainer.val_before_train=True",
        "trainer.resume_mode=auto", f"trainer.default_local_dir={run_dir / 'ckpt'}", "trainer.max_actor_ckpt_to_keep=null",
        f"trainer.validation_data_dir={run_dir / 'val'}", "trainer.logger=[console,file]",
        "trainer.project_name=tailsft-rebuttal", f"trainer.experiment_name={task['id'].replace('/', '-')}",
    ]


def val_means(val_dir, *, strict=False):
    """{step: mean reward over every validation sample} from verl's validation dumps (<step>.jsonl, field score)."""
    out = {}
    for f in Path(val_dir).glob("*.jsonl"):
        if not re.fullmatch(r"\d+", f.stem):
            continue
        scores = []
        for line in f.read_bytes().splitlines():
            if not line.strip():
                continue
            try:
                score = float(json.loads(line)["score"])
                if not math.isfinite(score):
                    raise ValueError("non-finite score")
            except (TypeError, ValueError, KeyError) as error:
                if strict:
                    raise RuntimeError(f"incomplete validation file: {f}") from error
                scores = []  # a live report may catch verl in the middle of an append
                break
            scores.append(score)
        if scores:
            out[int(f.stem)] = sum(scores) / len(scores)
    return out


def select(means, exported):
    """Mean-best over exported checkpoints; ties go to the earlier step."""
    cand = [s for s in sorted(exported) if s >= SELECT_FROM_STEP and s in means]
    if not cand:
        raise RuntimeError(f"no exported checkpoint with a validation score (exported {sorted(exported)}, scored {sorted(means)})")
    return max(cand, key=lambda s: (means[s], -s))


def ckpt_steps(ckpt_dir):
    return sorted(int(p.name.split("_")[-1]) for p in Path(ckpt_dir).glob("global_step_*") if p.name.split("_")[-1].isdigit())


def latest_step(ckpt_dir):
    try:
        return int((Path(ckpt_dir) / "latest_checkpointed_iteration.txt").read_text().strip())
    except (OSError, ValueError):
        return None


def planned_steps(folder, task):
    """Optimizer steps of the whole run: what verl printed at its last start (it drops overlong prompts before it
    counts batches), else the configured number."""
    try:
        found = re.findall(r"Total training steps: (\d+)", (Path(folder) / "logs" / "verl.log").read_text(errors="replace"))
    except OSError:
        found = []
    return int(found[-1]) if found else task["grpo"]["expected_steps"]


def trained(folder, task):
    """True when the last planned step is saved. verl must not be started then: after a resume it trains one more
    batch before it checks for the end (verl 0.6.1 RayPPOTrainer.fit)."""
    latest = latest_step(Path(folder) / "ckpt")
    return latest is not None and latest == planned_steps(folder, task)


def resume_step(ckpt, task, *, remember=False):
    """Keep an atomic copy of a published verl iteration. Never guess from a newly created shard directory."""
    pointer = ckpt / "latest_checkpointed_iteration.txt"
    backup = ckpt / "published.json"
    setting = {k: task[k] for k in ("id", "init", "seed", "grpo")}
    current = latest_step(ckpt)
    saved = read_json(backup, {})
    if saved and saved.get("setting") != setting:
        raise RuntimeError("GRPO settings have changed since the saved checkpoint")
    step = saved.get("step")
    if remember:
        # Called on poll while verl owns the pointer. Do not modify it here.
        if current is not None and current > (step or 0) and (ckpt / f"global_step_{current}" / "actor").is_dir():
            lease.check()
            write_json(backup, {"setting": setting, "step": current})
    elif step and (current is None or current < step):
        # Called only before launching verl, when the prior process is gone.
        if not (ckpt / f"global_step_{step}" / "actor").is_dir():
            raise RuntimeError(f"saved GRPO checkpoint {step} is missing")
        lease.check()
        tmp = pointer.with_name(f".restore-{os.getpid()}.tmp")
        tmp.write_text(str(step))
        lease.check()
        os.replace(tmp, pointer)
        current = step
    return current


def merge(step_dir, out, py=sys.executable):
    """verl FSDP shards -> Hugging Face folder (bf16), then EXPORT.json; returns True when done."""
    tmp = Path(str(out) + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    r = subprocess.run([py, "-m", "verl.model_merger", "merge", "--backend", "fsdp", "--local_dir", str(Path(step_dir) / "actor"),
                        "--target_dir", str(tmp)], capture_output=True, text=True)
    if r.returncode != 0 or not (tmp / "config.json").exists():
        raise RuntimeError(f"model merger failed for {step_dir}: {r.stdout[-1500:]} {r.stderr[-1500:]}")
    (tmp / "chat_template.jinja").write_text(prompts.chat_template())
    lease.check()                    # a merge takes minutes
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    write_json(Path(out) / "EXPORT.json", {"from": str(step_dir), "at": time.time()})
    return True


def thin(run_dir, models_dir, run_name, *, keep_latest=True):
    """Export every checkpoint older than the latest (all of them when keep_latest is False) and delete its shards."""
    ckpt = Path(run_dir) / "ckpt"
    latest = latest_step(ckpt)
    done = []
    for s in ckpt_steps(ckpt):
        if latest is None or s > latest or (keep_latest and s == latest):
            continue
        lease.check()
        out = Path(models_dir) / f"grpo-{run_name}-u{s}"
        if not (out / "EXPORT.json").is_file():
            merge(ckpt / f"global_step_{s}", out)
        if not isinstance(read_json(out / "EXPORT.json"), dict):
            raise RuntimeError(f"missing GRPO export for step {s}")
        lease.check()
        shutil.rmtree(ckpt / f"global_step_{s}", ignore_errors=True)
        done.append(s)
    return done


def exported_steps(models_dir, run_name):
    out = []
    for p in Path(models_dir).glob(f"grpo-{run_name}-u*"):
        m = re.fullmatch(rf"grpo-{re.escape(run_name)}-u(\d+)", p.name)
        if m and isinstance(read_json(p / "EXPORT.json"), dict):
            out.append(int(m.group(1)))
    return sorted(out)


def run(work, runs, task, code, progress):
    from .evaluate import exported, model_dir
    folder = Path(runs) / task["id"]
    folder.mkdir(parents=True, exist_ok=True)
    name = task["id"].split("/", 1)[1]
    models_dir = Path(work) / "models"
    start = model_dir(work, f"sft-{task['init']}-final")
    if not exported(start):
        raise RuntimeError(f"no SFT export at {start}")
    data_dir = folder / "data"
    data_dir.mkdir(exist_ok=True)
    if not (data_dir / "val.parquet").exists():
        for split in ("train", "val"):
            rows = [json.loads(l) for l in (Path(work) / "data" / "grpo" / f"{split}.jsonl").read_text().splitlines() if l.strip()]
            write_parquet(parquet_rows(rows, split), data_dir / f"{split}.parquet")
    gpus = children.gpu_ids()
    starts = len(list((folder / "logs").glob("verl-start-*.jsonl"))) if (folder / "logs").exists() else 0
    (folder / "logs").mkdir(exist_ok=True)
    env = dict(os.environ, VERL_FILE_LOGGER_PATH=str(folder / "logs" / f"verl-start-{starts + 1}.jsonl"),
               RAY_TMPDIR=os.environ.get("RAY_TMPDIR") or f"/tmp/sp-{os.getuid()}-ray", HYDRA_FULL_ERROR="1")
    Path(env["RAY_TMPDIR"]).mkdir(parents=True, exist_ok=True)
    marker = folder / "TRAINED.json"
    ckpt = folder / "ckpt"

    def poll():
        resume_step(ckpt, task, remember=True)
        thin(folder, models_dir, name)
        progress(total=task["grpo"]["expected_steps"], done=latest_step(ckpt) or 0)

    # A previous worker could write TRAINED after a clean but early exit.
    # Trust the committed iteration, never an uncommitted global_step_* directory.
    latest = resume_step(ckpt, task)
    if latest is None and (marker.exists() or (ckpt / "latest_checkpointed_iteration.txt").exists()):
        raise RuntimeError("GRPO checkpoint pointer missing or unreadable, refusing to restart from zero")
    if latest is not None and latest > planned_steps(folder, task):
        raise RuntimeError(f"GRPO checkpoint {latest} exceeds the planned steps")
    if not trained(folder, task):
        if latest is not None and not (ckpt / f"global_step_{latest}" / "actor").is_dir():
            raise RuntimeError(f"cannot resume GRPO from missing checkpoint {latest}")
        resume_step(ckpt, task, remember=True)
        lease.check()
        argv = [sys.executable, "-m", "verl.trainer.main_ppo", *overrides(task, start, data_dir, folder, len(gpus))]
        with children.StopOnSignal(folder):
            try:
                children.run([("verl", argv, env)], folder, grace=1800, poll=60, on_poll=poll)
            finally:
                subprocess.run([sys.executable, "-m", "ray.scripts.scripts", "stop", "--force"], capture_output=True, env=env)
    total = planned_steps(folder, task)
    latest = latest_step(ckpt)
    if latest != total:
        raise RuntimeError(f"GRPO ended at checkpoint {latest}, expected {total}. Keeping resume shards.")
    means = val_means(folder / "val", strict=True)
    if total not in means:
        raise RuntimeError(f"no validation score for final GRPO checkpoint {total}")
    if not (ckpt / f"global_step_{total}" / "actor").is_dir() and total not in exported_steps(models_dir, name):
        raise RuntimeError(f"missing final GRPO checkpoint {total}")
    lease.check()
    write_json(marker, {"at": time.time(), "latest": total})
    thin(folder, models_dir, name, keep_latest=False)
    steps = exported_steps(models_dir, name)
    if not steps or steps[-1] != total:
        raise RuntimeError(f"GRPO exports do not end at step {total}: {steps}")
    sel = select(means, steps)
    result = {"selected_step": sel, "last_step": max(steps), "exported_steps": steps,
              "val_mean": {str(k): v for k, v in sorted(means.items())}, "init": task["init"], "code": code}
    progress(total=total, done=max(steps))
    return result
