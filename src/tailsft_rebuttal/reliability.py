"""TailSFT-specific evidence for the shared recovery monitor."""
from __future__ import annotations

from pathlib import Path
import time

from . import checkpoints, children, lease
from .resume import append, read_json


def model_key(task):
    if task.get("kind") == "grpo" and task.get("init"):
        return "sft:" + task["init"]
    if task.get("kind") in ("sft", "init_ce"):
        return "base"
    return task.get("model")


def log_cost(folder, checkpoint, seconds):
    """Measure the checkpoint on the writer. Unknown byte counts are not replaced with estimates."""
    try:
        size = sum(p.stat().st_size for p in checkpoint.rglob("*") if p.is_file() and not p.is_symlink())
        if size:
            lease.check()
            append(folder / "checkpoint-cost.jsonl", [{"seconds": seconds, "bytes": size}])
    except OSError as error:
        print(f"checkpoint cost unavailable: {error}", flush=True)


def check_progress(folder, run):
    """A chatty NCCL process can keep its log fresh while no optimizer update completes."""
    limit = children.STALL_SECONDS
    if limit <= 0 or children.should_stop(folder):
        return
    age = time.time() - run.row["progress_at"]
    if age > limit:
        # A long export or checkpoint can legitimately take longer than the normal stall window.
        for path in (folder / "ckpt").rglob("*"):
            try:
                if path.is_file() and time.time() - path.stat().st_mtime <= limit:
                    return
            except FileNotFoundError:
                continue
        raise children.Stalled(f"no optimizer progress or checkpoint writes for {int(age)}s")


def _eval(item, result):
    required, metrics = [], {}
    for model, values in result.items():
        groups = ["all"]
        if item["bench"] == "m500":
            groups.append("L5")
        for group in groups:
            table = values.get("tables", {}).get(group, {})
            for k in ("1", "16") if item["bench"] != "pilot" else ("1",):
                key = f"{model}/{group}/p@{k}"
                required.append(key)
                metrics[key] = table.get(k, {}).get("mean")
    return required, metrics


def records(runs, cfg, rows):
    states = {r["id"]: r["state"] for r in rows}
    for task in cfg["tasks"]:
        key, kind = task["id"], task["kind"]
        folder = Path(runs) / key
        record = dict(id=key, done=states.get(key) == "DONE", config=checkpoints.fingerprint(task))
        if model_key(task):
            record["model"] = model_key(task)
        if kind in ("sft", "grpo"):
            seed = task.get("seed", task.get("sft", {}).get("seed"))
            record.update(seed=seed, arm=task.get("name", task.get("init")), group=f"{kind}/seed-{seed}")
        if record["done"]:
            result = read_json(folder / "COMPLETE.json", {}).get("result", {})
            if kind == "grpo":
                from .grpo import planned_steps
                record.update(budget=planned_steps(folder, task), used=result.get("last_step"),
                              train=result.get("train_reward"), heldout=result.get("heldout_reward"),
                              required=["selected_step", "last_step"],
                              metrics={k: result.get(k) for k in ("selected_step", "last_step")},
                              outputs=result.get("validation_hash"))
            elif kind == "sft":
                total = result.get("plan", {}).get("total_steps")
                used = read_json(folder / "DONE.json", {}).get("steps")
                outputs = {"history": result["history"]} if "history" in result else {}
                if result.get("plan", {}).get("inputs"):
                    outputs["inputs"] = checkpoints.fingerprint(result["plan"]["inputs"])
                record.update(budget=total, used=used, required=["steps"], metrics={"steps": used}, outputs=outputs)
            elif kind == "eval":
                required, metrics = _eval(task, result)
                summary = read_json(folder / "summary.json", {})
                record.update(required=required, metrics=metrics, outputs=summary.get("files"))
            elif kind == "init_ce":
                record.update(outputs={"initial_ce": result["file"]} if "file" in result else None, required=["mean"], metrics={"mean": result.get("mean")})
        yield record
