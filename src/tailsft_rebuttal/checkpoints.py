"""Inventory and recover published training states. Never infer a commit from a directory name."""
from __future__ import annotations

import hashlib
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import shutil
import time

from . import lease, h100_recovery as rec_ops
from .resume import read_json, read_lines, write_json


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=2048)
def _cached(path, identity):
    return rec_ops.io_retry(lambda: digest(path))


def file_id(path):
    stat = rec_ops.io_retry(path.stat)
    return _cached(path, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def signature(spec):
    return fingerprint({k: v for k, v in spec.items() if k not in ("model", "data", "export_dir", "ckpt_minutes")})


def inputs(spec):
    if "data" not in spec:
        return None
    from .data import BASE_MODEL
    names = ["train_tok.npz"]
    if spec.get("rule") == "tail":
        names.append("train_init_ce.npy")
    return {"model": list(BASE_MODEL), "data": {k: file_id(Path(spec["data"]) / k) for k in names}}


def inventory(folder, kind):
    """Check the required files of a DCP or pinned verl 0.6.1 FSDP checkpoint before publishing it."""
    folder = Path(folder)
    if kind == "sft":
        paths = [folder / ".metadata", *sorted(folder.glob("*.distcp"))]
        if len(paths) < 2:
            raise ValueError("checkpoint has no DCP shards")
        rng = sorted(folder.glob("rng-*.json"))
        if rng:
            world = int(rng[0].stem.split("-")[1])
            if not 0 < world <= 1024 or set(rng) != {folder / f"rng-{world}-{i}.json" for i in range(world)}:
                raise ValueError("incomplete rank RNG snapshots")
            paths.extend(rng)
    else:
        actor = folder / "actor"
        first = list(actor.glob("model_world_size_*_rank_0.pt"))
        if len(first) != 1:
            raise ValueError("checkpoint has no unique actor rank 0")
        world = int(first[0].name.split("_")[3])
        if not 0 < world <= 1024:
            raise ValueError("invalid checkpoint world size")
        paths = [folder / "data.pt", *(actor / f"{field}_world_size_{world}_rank_{rank}.pt"
                                      for rank in range(world) for field in ("model", "optim", "extra_state"))]
    files = {}
    for path in paths:
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"missing checkpoint shard {path}")
        files[str(path.relative_to(folder))] = file_id(path)
    return files


def history_digest(log, step, *, final=False):
    rows = read_lines(log)
    if not final:
        rows = rows[:step]
    if len(rows) != step or any(not isinstance(row, dict) or row.get("step") != i
                                or any(not math.isfinite(row.get(k, 0)) for k in ("loss_kept", "loss_all", "gnorm"))
                                for i, row in enumerate(rows)):
        raise ValueError(f"incomplete training log before checkpoint {step}")
    for row in rows:
        if "sel" in row:
            ids = [i for micro in row["sel"] for i in micro["ids"]]
            if (not ids or len(set(ids)) != len(ids) or any(type(i) is not int or i < 0 for i in ids)
                    or any(len(m["ids"]) != len(m[k]) for m in row["sel"] for k in ("ce", "margin", "keep"))):
                raise ValueError(f"incomplete or duplicate selection at step {row['step']}")
    return fingerprint(rows)


def sft_record(root, name, step, spec):
    return {"step": step, "dir": name, "at": time.time(), "setting": signature(spec),
            "inputs": inputs(spec),
            "files": inventory(root / name, "sft"),
            "history": history_digest(root.parent / "steps.jsonl", step)}


def publish_sft(root, record):
    lease.check()
    previous = read_json(root / "latest.json")
    older = read_json(root / "previous.json")
    rotate = isinstance(previous, dict) and previous.get("dir") != record["dir"]
    # Publish the pair in one rename. A kill between the two pointer updates must leave two choices.
    if rotate:
        previous = {k: v for k, v in previous.items() if k != "fallback"}
    published = {**record, "fallback": previous} if rotate else record
    write_json(root / "latest.json", published, guard=lease.check)
    if rotate:
        write_json(root / "previous.json", previous, guard=lease.check)
    if isinstance(older, dict) and isinstance(previous, dict) and older.get("dir") not in (previous.get("dir"), record["dir"]):
        old = older.get("dir")
        if isinstance(old, str) and re.fullmatch(r"step_\d+(?:_[a-f0-9]{32})?", old):
            lease.check()
            shutil.rmtree(root / old, ignore_errors=True)


def choose_sft(root, spec):
    """Check both the journal prefix and all shards. Repair the pointer only after verification."""
    current, prior = root / "latest.json", root / "previous.json"
    latest = read_json(current)
    fallback = latest.get("fallback") if isinstance(latest, dict) else None
    for source, rec in (("latest.json", latest), ("fallback", fallback), ("previous.json", read_json(prior))):
        try:
            if not isinstance(rec, dict) or type(rec.get("step")) is not int or rec["step"] <= 0:
                continue
            if not re.fullmatch(fr"step_{rec['step']:07d}(?:_[a-f0-9]{{32}})?", str(rec.get("dir"))):
                continue
            if rec.get("setting", signature(spec)) != signature(spec):
                raise RuntimeError("incompatible checkpoint: SFT checkpoint settings changed")
            actual = sft_record(root, rec["dir"], rec["step"], spec)
            if "inputs" in rec and rec["inputs"] != actual["inputs"]:
                raise RuntimeError("incompatible dataset: SFT checkpoint training inputs changed")
            # Older checkpoints have no digests. Check their DCP structure and attach the first verified inventory.
            legacy = not {"files", "setting", "history"}.intersection(rec)
            if not legacy and any(actual[k] != rec.get(k) for k in ("files", "history", "setting")):
                continue
        except (FileNotFoundError, ValueError, TypeError, AttributeError, KeyError):
            continue
        if legacy or source != "latest.json":
            lease.check()
            write_json(root / "latest.json", actual, guard=lease.check)
            print(f"verified SFT state from {source}, step {actual['step']}", flush=True)
        return actual
    if current.exists() or prior.exists():
        raise RuntimeError("no verified SFT checkpoint, preserving both generations and update history")
    return None
