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
While verl runs, the two most recent verified checkpoints retain optimizer shards. Scheduled checkpoints
are exported to bf16 Hugging Face folders ($WORK/models/grpo-<run>-u<step>, verl.model_merger). Resume-only
checkpoints never enter selection. Validation generations go to val/<step>.jsonl (verl validation_data_dir); the selected step
is read from them. verl's file logger truncates its file on every start, so each start writes its own log."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import checkpoints, children, h100_ops as ops, lease, operations, prompts, storage
from .export import valid_export, valid_weights
from .resume import read_json, read_lines, write_json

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
        # Ranks wait for each other after saves on the shared volume and rollouts of uneven length. verl aborts them after
        # 600 s by default; same limit as SFT (sft.COLLECTIVE_TIMEOUT). Key read in verl 0.6.1 config/ppo_trainer.yaml.
        "actor_rollout_ref.nccl_timeout=21600",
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


def _input_id(text):
    return hashlib.sha256(text.encode()).hexdigest()


def validation_plan(rows, tokenizer, config):
    """Match verl 0.6.1 RLHFDataset.maybe_filter_out_long_prompts and RayPPOTrainer._validate."""
    inputs = Counter()
    for prompt in rows:
        ids = tokenizer.apply_chat_template(prompt, add_generation_prompt=True, tokenize=True, return_dict=False)
        if len(ids) <= config["prompt_len"]:
            text = tokenizer.decode(ids, skip_special_tokens=True)
            inputs[_input_id(text)] += config["n"]
    if not inputs or config["n"] < 1:
        raise RuntimeError("no validation samples after filtering")
    return {"inputs": dict(inputs), "n": config["n"], "prompt_len": config["prompt_len"],
            "rows": sum(inputs.values()), "before_filter": len(rows)}


def expected_validation(work, parquet, model, config):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    rows = pq.read_table(parquet, columns=["prompt"]).column("prompt").to_pylist()
    manifest = read_json(Path(work) / "data/grpo/manifest.json", {})
    if len(rows) != manifest.get("val"):
        raise RuntimeError("validation parquet does not match the prepared dataset")
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    return validation_plan(rows, tokenizer, config)


def val_means(val_dir, *, strict=False, expected=None, steps=None):
    """{step: mean reward over every validation sample} from verl's validation dumps (<step>.jsonl, field score)."""
    out = {}
    files = (Path(val_dir).glob("*.jsonl") if steps is None else
             (Path(val_dir) / f"{s}.jsonl" for s in steps))
    for f in files:
        if not re.fullmatch(r"\d+", f.stem):
            continue
        scores, inputs = [], Counter()
        if not f.is_file():
            if strict:
                raise RuntimeError(f"missing validation file: {f}")
            continue
        for line in f.read_bytes().splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                score = float(row["score"])
                if expected is not None:
                    if row["step"] != int(f.stem) or not isinstance(row["input"], str):
                        raise ValueError("wrong validation step or prompt")
                    inputs[_input_id(row["input"])] += 1
                if not math.isfinite(score):
                    raise ValueError("non-finite score")
            except (TypeError, ValueError, KeyError) as error:
                if strict:
                    raise RuntimeError(f"incomplete validation file: {f}") from error
                scores = []  # a live report may catch verl in the middle of an append
                break
            scores.append(score)
        if expected is not None and (len(scores) != expected["rows"] or inputs != expected["inputs"]):
            if strict:
                raise RuntimeError(f"incomplete validation file: {f}: got {len(scores)} rows, expected "
                                   f"{expected['rows']} with {expected['n']} samples per retained prompt")
            continue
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


def setting(task):
    return {k: task[k] for k in ("id", "init", "seed", "grpo")}


def resume_step(ckpt, task, *, remember=False):
    """Check published generations, never infer a committed update from a directory name."""
    pointer = ckpt / "latest_checkpointed_iteration.txt"
    backup = ckpt / "published.json"
    now = setting(task)
    current = latest_step(ckpt)
    previous = ckpt / "previous.json"
    records = {}
    valid_backup = not backup.exists()
    for path in (backup, previous):
        rec = read_json(path)
        if isinstance(rec, dict) and type(rec.get("step")) is int and rec["step"] > 0:
            if rec.get("setting") != now:
                raise RuntimeError("GRPO settings have changed since the saved checkpoint")
            records.setdefault(rec["step"], rec)
            if path == backup:
                valid_backup = True
    if valid_backup and current is not None and current > 0:
        records.setdefault(current, {"step": current, "setting": now})
    if not records:
        if not remember and (backup.exists() or previous.exists()):
            raise RuntimeError("GRPO checkpoint pointer and backups unreadable")
        return None
    if remember and current is None:
        return None  # the driver may be rewriting the pointer
    good = []
    for step, rec in sorted(records.items(), reverse=True):
        try:
            files = checkpoints.inventory(ckpt / f"global_step_{step}", "grpo")
        except (ValueError, FileNotFoundError):
            continue
        if "files" in rec and files != rec["files"]:
            continue
        good.append({**rec, "files": files})
        if len(good) == 2:
            break
    if not good or (remember and current != good[0]["step"]):
        raise RuntimeError("missing final or damaged GRPO checkpoint, no verified resume at published step")
    step = good[0]["step"]
    if len(good) > 1 and read_json(previous) != good[1]:
        lease.check()
        write_json(previous, good[1])
    if not remember and current != step:
        # If a retry of the same step is killed, do not mistake the bad generation for a new one.
        lease.check()
        tmp = pointer.with_name(f".restore-{os.getpid()}.tmp")
        tmp.write_text(str(step))
        lease.check()
        os.replace(tmp, pointer)
    if read_json(backup) != good[0]:
        lease.check()
        write_json(backup, good[0])
    return step


def resume_only(ckpt, step):
    return (ckpt / f"resume-only-{step}.json").is_file()


def isolate_replay(folder, models, name, step):
    """Unpublished tails may belong to a rejected checkpoint. Keep them outside the active trajectory."""
    ckpt = folder / "ckpt"
    dest = folder / "rejected" / str(time.time_ns())
    candidates = [(s, ckpt / f"global_step_{s}") for s in ckpt_steps(ckpt)]
    for subdir, ext in (("train-rewards", "json"), ("val", "jsonl")):
        candidates.extend((int(p.stem), p) for p in (folder / subdir).glob(f"*.{ext}") if p.stem.isdigit())
    candidates.extend((s, models / f"grpo-{name}-u{s}") for s in exported_steps(models, name))
    for at, path in candidates:
        if at > step:
            lease.check()
            target = dest / path.parent.name / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            path.rename(target)


def rewards(folder, means, total):
    """Read measured training rewards. Old launches only have verl file logs."""
    train = {}
    logs = folder / "logs"
    for log in sorted(logs.glob("verl-start-*.jsonl"), key=lambda p: int(p.stem.rsplit("-", 1)[1])):
        for row in read_lines(log):
            data = row.get("data", {}) if isinstance(row, dict) else {}
            if isinstance(data, dict) and "critic/rewards/mean" in data:
                train[row["step"]] = data["critic/rewards/mean"]
    for path in (folder / "train-rewards").glob("*.json"):
        row = read_json(path)
        if not isinstance(row, dict) or row.get("step") != int(path.stem):
            raise RuntimeError(f"damaged training reward: {path}")
        train[row["step"]] = row.get("mean")
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in train.values()):
        raise RuntimeError("invalid training reward")
    issues = ops.audit_curve(train, means, total)
    if issues:
        raise RuntimeError("incomplete reward curve: " + ", ".join(issues))
    return {"train_reward": {str(k): train[k] for k in sorted(train)},
            "heldout_reward": {str(k): means[k] for k in sorted(means)}}


MERGE_SECONDS = 3600.0   # a merge takes minutes; one that hangs on the shared volume holds the worker, and with it all GPUs


def run_merger(argv):
    """(exit code, end of the output). The merger and everything it started end when the time is over."""
    with tempfile.TemporaryFile() as out:
        p = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
                             env={**os.environ, **lease.handle()})
        try:
            code = p.wait(timeout=MERGE_SECONDS)
        except subprocess.TimeoutExpired:
            raise children.Stalled(f"model merger not finished after {MERGE_SECONDS:.0f} s; the checkpoint is kept and "
                                   "merged again at the next try") from None
        finally:
            if p.poll() is None:
                children.kill_tree(p)
        out.seek(0)
        return code, out.read()[-3000:].decode(errors="replace")


def merge(step_dir, out, py=sys.executable):
    """verl FSDP shards -> Hugging Face folder (bf16), then EXPORT.json; returns True when done."""
    tmp = Path(str(out) + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    code, said = run_merger([py, "-m", "verl.model_merger", "merge", "--backend", "fsdp", "--local_dir",
                             str(Path(step_dir) / "actor"), "--target_dir", str(tmp)])
    if code != 0 or not valid_weights(tmp):
        raise RuntimeError(f"model merger failed for {step_dir}: {said}")
    (tmp / "chat_template.jinja").write_text(prompts.chat_template())
    lease.check()                    # a merge takes minutes
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    write_json(Path(out) / "EXPORT.json", {"from": str(step_dir), "at": time.time()})
    return True


def thin(run_dir, models_dir, run_name, *, expected, keep_latest=True):
    """Export every checkpoint older than the latest (all of them when keep_latest is False) and delete its shards."""
    ckpt = Path(run_dir) / "ckpt"
    latest = latest_step(ckpt)
    eligible = [s for s in ckpt_steps(ckpt) if latest is not None and (s < latest or (not keep_latest and s == latest))]
    targets = [s for s in eligible if not resume_only(ckpt, s)]
    val_means(Path(run_dir) / "val", expected=expected, steps=targets, strict=True)
    hashes = {s: checkpoints.file_id(Path(run_dir) / "val" / f"{s}.jsonl") for s in targets}
    for s in targets:
        lease.check()
        out = Path(models_dir) / f"grpo-{run_name}-u{s}"
        if not (out / "EXPORT.json").is_file():
            merge(ckpt / f"global_step_{s}", out)
        if not valid_export(out, step=s):
            raise RuntimeError(f"missing GRPO export for step {s}")
    # Merging can take minutes. Recheck the input files before removing any source.
    val_means(Path(run_dir) / "val", expected=expected, steps=targets, strict=True)
    for s in targets:
        if hashes[s] != checkpoints.file_id(Path(run_dir) / "val" / f"{s}.jsonl"):
            raise RuntimeError(f"GRPO validation changed during export at step {s}")
        if not valid_export(Path(models_dir) / f"grpo-{run_name}-u{s}", step=s):
            raise RuntimeError(f"incomplete GRPO export for step {s}")
    keep = set()
    if keep_latest:
        for name in ("published.json", "previous.json"):
            record = read_json(ckpt / name)
            if isinstance(record, dict) and "files" in record:
                keep.add(record["step"])
        if keep:
            # A newer pointer might have appeared while exporting. Never delete its predecessor.
            keep.update(ckpt_steps(ckpt)[-2:])
    for s in eligible:
        if s in keep:
            continue
        lease.check()
        shutil.rmtree(ckpt / f"global_step_{s}", ignore_errors=True)
    return targets


def exported_steps(models_dir, run_name):
    out = []
    for p in Path(models_dir).glob(f"grpo-{run_name}-u*"):
        m = re.fullmatch(rf"grpo-{re.escape(run_name)}-u(\d+)", p.name)
        if m and valid_export(p, step=int(m.group(1))):
            out.append(int(m.group(1)))
    return sorted(out)


def complete_result(folder, task, models, result):
    """Recheck published artifacts when the queue encounters an existing completion marker."""
    name = task["id"].split("/", 1)[1]
    total = result.get("last_step")
    steps = result.get("exported_steps")
    if "setting" not in result:      # written before results named their settings: stays valid while its exports are there
        return (isinstance(steps, list) and bool(steps) and total == planned_steps(folder, task) and total in steps
                and result.get("selected_step") in steps
                and all(type(s) is int and valid_export(models / f"grpo-{name}-u{s}", step=s) for s in steps))
    if (not isinstance(total, int) or total <= 0 or total != planned_steps(folder, task)
            or result.get("setting") != checkpoints.fingerprint(task)
            or not isinstance(steps, list) or not steps or any(type(s) is not int or s <= 0 for s in steps)
            or steps != sorted(set(steps)) or steps[-1] != total or result.get("selected_step") not in steps
            or not set(range(task["grpo"]["save_freq"], total, task["grpo"]["save_freq"])).issubset(steps)):
        return False
    sizes = result.get("validation_bytes")
    if not isinstance(sizes, dict):
        return False
    try:
        train = result["train_reward"]
        heldout = result["heldout_reward"]
        if (not isinstance(train, dict) or not isinstance(heldout, dict) or heldout != result.get("val_mean")
                or any(type(v) not in (int, float) or not math.isfinite(v) for v in [*train.values(), *heldout.values()])
                or ops.audit_curve([int(k) for k in train], [int(k) for k in heldout], total)
                or result["selected_step"] != max(steps, key=lambda k: (heldout[str(k)], -k))
                or read_json(folder / "rewards.json") != {"train_reward": train, "heldout_reward": heldout}):
            return False
        return all((folder / "val" / f"{s}.jsonl").stat().st_size == sizes.get(str(s))
                   and checkpoints.file_id(folder / "val" / f"{s}.jsonl") == result["validation_hash"][str(s)]
                   and valid_export(models / f"grpo-{name}-u{s}", step=s) for s in steps)
    except (OSError, KeyError, ValueError, TypeError) as error:
        storage.reraise(error)
        return False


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
    expected = expected_validation(work, data_dir / "val.parquet", start, task["grpo"])
    plan_file = folder / "validation-plan.json"
    if plan_file.exists() and read_json(plan_file) != expected:
        raise RuntimeError("validation inputs or sampling changed since the previous run")
    lease.check()
    write_json(plan_file, expected)
    gpus = children.gpu_ids()
    starts = max((int(p.stem.rsplit("-", 1)[1]) for p in (folder / "logs").glob("verl-start-*.jsonl")), default=0)
    (folder / "logs").mkdir(exist_ok=True)
    env = dict(os.environ, VERL_FILE_LOGGER_PATH=str(folder / "logs" / f"verl-start-{starts + 1}.jsonl"),
               RAY_TMPDIR=os.environ.get("RAY_TMPDIR") or f"/tmp/sp-{os.getuid()}-ray", HYDRA_FULL_ERROR="1")
    Path(env["RAY_TMPDIR"]).mkdir(parents=True, exist_ok=True)
    marker = folder / "TRAINED.json"
    ckpt = folder / "ckpt"

    def poll():
        saved = resume_step(ckpt, task, remember=True)
        if saved:
            thin(folder, models_dir, name, expected=expected)
        step = max((int(p.stem) for p in (folder / "train-rewards").glob("*.json")), default=0)
        total = planned_steps(folder, task)
        progress(total=total, done=saved or 0, saved=bool(saved))
        operations.observe({"done": step, "total": total}, saved=False)

    # A previous worker could write TRAINED after a clean but early exit.
    # Trust the committed iteration, never an uncommitted global_step_* directory.
    latest = latest_step(ckpt)
    if not (trained(folder, task) and latest in exported_steps(models_dir, name)
            and not (ckpt / f"global_step_{latest}").exists()):
        latest = resume_step(ckpt, task)
    elif (read_json(ckpt / "published.json") or {}).get("setting", setting(task)) != setting(task):
        raise RuntimeError("incompatible checkpoint: GRPO settings have changed since this run was trained")
    if latest is None and (marker.exists() or (folder / "COMPLETE.json").exists()
                           or (ckpt / "latest_checkpointed_iteration.txt").exists() or (ckpt / "published.json").exists()):
        raise RuntimeError("GRPO checkpoint pointer missing or unreadable, refusing to restart from zero")
    if latest is not None and latest > planned_steps(folder, task):
        raise RuntimeError(f"GRPO checkpoint {latest} exceeds the planned steps")
    if not trained(folder, task):
        if latest is not None and not (ckpt / f"global_step_{latest}" / "actor").is_dir():
            raise RuntimeError(f"cannot resume GRPO from missing checkpoint {latest}")
        resume_step(ckpt, task, remember=True)
        lease.check()
        isolate_replay(folder, models_dir, name, latest or 0)
        args = overrides(task, start, data_dir, folder, len(gpus))
        if latest and resume_only(ckpt, latest):
            args[args.index("trainer.val_before_train=True")] = "trainer.val_before_train=False"
        argv = [sys.executable, "-m", "tailsft_rebuttal.verl_entry", *args]
        with children.StopOnSignal(folder):
            try:
                children.run([("verl", argv, env)], folder, grace=1800, poll=60, on_poll=poll)
            finally:
                try:
                    subprocess.run([sys.executable, "-m", "ray.scripts.scripts", "stop", "--force"], capture_output=True, env=env,
                                   timeout=300)
                except (OSError, subprocess.SubprocessError) as e:   # must not hide the error of the training
                    print(f"ray stop: {e}", flush=True)
    total = planned_steps(folder, task)
    latest = latest_step(ckpt)
    if latest != total:
        raise RuntimeError(f"GRPO ended at checkpoint {latest}, expected {total}. Keeping resume shards.")
    means = val_means(folder / "val", strict=True, expected=expected)
    if total not in means:
        raise RuntimeError(f"no validation score for final GRPO checkpoint {total}")
    if not (ckpt / f"global_step_{total}" / "actor").is_dir() and total not in exported_steps(models_dir, name):
        raise RuntimeError(f"missing final GRPO checkpoint {total}")
    freq = task["grpo"]["save_freq"]
    available = set(exported_steps(models_dir, name)) | {s for s in ckpt_steps(ckpt) if not resume_only(ckpt, s)}
    required = set(range(freq, total, freq)) | {total}
    if not required <= available or not available <= means.keys() or max(available) > total:
        raise RuntimeError("missing or inconsistent GRPO checkpoints and validation scores")
    if (ckpt / f"global_step_{total}").exists():
        resume_step(ckpt, task, remember=True)
    curve = rewards(folder, means, total)
    hashes = {str(s): checkpoints.file_id(folder / "val" / f"{s}.jsonl") for s in available}
    lease.check()
    write_json(folder / "rewards.json", curve)
    thin(folder, models_dir, name, expected=expected, keep_latest=False)
    steps = exported_steps(models_dir, name)
    if steps != sorted(available):
        raise RuntimeError(f"GRPO exports do not end at step {total}: {steps}")
    sel = select(means, steps)
    result = {"selected_step": sel, "last_step": max(steps), "exported_steps": steps, "setting": checkpoints.fingerprint(task),
              **curve, "validation_hash": hashes,
              "validation_bytes": {str(s): (folder / "val" / f"{s}.jsonl").stat().st_size for s in steps},
              "val_mean": {str(k): v for k, v in sorted(means.items())}, "init": task["init"], "code": code}
    lease.check()
    write_json(marker, {"at": time.time(), "latest": total})
    progress(total=total, done=max(steps))
    return result
