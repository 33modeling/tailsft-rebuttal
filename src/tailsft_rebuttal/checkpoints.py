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

from . import lease
from .resume import read_json, read_lines, write_json


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=2048)
def _cached(path, identity):
    return digest(path)


def file_id(path):
    stat = path.stat()
    return _cached(path, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def signature(spec):
    return fingerprint({k: v for k, v in spec.items() if k not in ("model", "data", "export_dir", "ckpt_minutes")})


def inventory(folder, kind):
    """Check the required files of a DCP or pinned verl 0.6.1 FSDP checkpoint before publishing it."""
    folder = Path(folder)
    if kind == "sft":
        paths = [folder / ".metadata", *sorted(folder.glob("*.distcp"))]
        if len(paths) < 2:
            raise ValueError("checkpoint has no DCP shards")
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


def history_digest(log, step):
    rows = read_lines(log)[:step]
    if len(rows) != step or any(not isinstance(row, dict) or row.get("step") != i
                                or any(not math.isfinite(row.get(k, 0)) for k in ("loss_kept", "loss_all", "gnorm"))
                                for i, row in enumerate(rows)):
        raise ValueError(f"incomplete training log before checkpoint {step}")
    return fingerprint(rows)


def sft_record(root, name, step, spec):
    return {"step": step, "dir": name, "at": time.time(), "setting": signature(spec),
            "files": inventory(root / name, "sft"),
            "history": history_digest(root.parent / "steps.jsonl", step)}


def publish_sft(root, record):
    lease.check()
    previous = read_json(root / "latest.json")
    older = read_json(root / "previous.json")
    if isinstance(previous, dict) and previous.get("dir") != record["dir"]:
        write_json(root / "previous.json", previous)
    lease.check()
    write_json(root / "latest.json", record)
    if isinstance(older, dict) and isinstance(previous, dict) and older.get("dir") not in (previous.get("dir"), record["dir"]):
        old = older.get("dir")
        if isinstance(old, str) and re.fullmatch(r"step_\d+(?:_[a-f0-9]{32})?", old):
            lease.check()
            shutil.rmtree(root / old, ignore_errors=True)


def choose_sft(root, spec):
    """Check both the journal prefix and all shards. Repair the pointer only after verification."""
    seen = False
    for pointer in (root / "latest.json", root / "previous.json"):
        if not pointer.exists():
            continue
        seen = True
        try:
            rec = json.loads(pointer.read_text())
            if not isinstance(rec, dict) or type(rec.get("step")) is not int or rec["step"] <= 0:
                continue
            if not re.fullmatch(fr"step_{rec['step']:07d}(?:_[a-f0-9]{{32}})?", str(rec.get("dir"))):
                continue
            if rec.get("setting", signature(spec)) != signature(spec):
                raise RuntimeError("SFT checkpoint settings changed")
            actual = sft_record(root, rec["dir"], rec["step"], spec)
            # Older checkpoints have no digests. Check their DCP structure and attach the first verified inventory.
            legacy = not {"files", "setting", "history"}.intersection(rec)
            if not legacy and any(actual[k] != rec.get(k) for k in ("files", "history", "setting")):
                continue
        except (FileNotFoundError, ValueError, TypeError, AttributeError):
            continue
        if legacy or pointer.name == "previous.json":
            lease.check()
            write_json(root / "latest.json", actual)
            print(f"verified SFT state from {pointer.name}, step {actual['step']}", flush=True)
        return actual
    if seen:
        raise RuntimeError("no verified SFT checkpoint, preserving both generations and update history")
    return None
