"""Rank-local RNG snapshots. JSON avoids executable deserialization from shared storage."""
from __future__ import annotations

import base64
import random

import numpy as np

from . import lease
from .resume import read_json, write_json


def capture():
    import torch
    def pack(tensor):
        return base64.b64encode(tensor.cpu().numpy().tobytes()).decode("ascii")
    name, keys, pos, gaussian, cached = np.random.get_state()
    return {"python": random.getstate(), "numpy": [name, keys.tolist(), pos, gaussian, cached],
            "torch": pack(torch.get_rng_state()),
            "cuda": pack(torch.cuda.get_rng_state()) if torch.cuda.is_available() else None}


def restore(state):
    import torch
    def tensor(text):
        return torch.from_numpy(np.frombuffer(base64.b64decode(text, validate=True), dtype=np.uint8).copy())
    version, keys, gaussian = state["python"]
    random.setstate((version, tuple(keys), gaussian))
    name, array, pos, flag, cached = state["numpy"]
    np.random.set_state((name, np.asarray(array, dtype=np.uint32), pos, flag, cached))
    torch.set_rng_state(tensor(state["torch"]))
    if (state["cuda"] is not None) != torch.cuda.is_available():
        raise RuntimeError("incompatible checkpoint: SFT device type changed, cannot restore exact RNG state")
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(tensor(state["cuda"]))


def save(folder, state, rank, world):
    lease.check()
    write_json(folder / f"rng-{world}-{rank}.json", state)


def load(folder, record, rank, world):
    if not any(k.startswith("rng-") for k in record["files"]):
        print("legacy checkpoint has no RNG state, exact stochastic replay unverified", flush=True)
        return
    key = f"rng-{world}-{rank}.json"
    if key not in record["files"]:
        raise RuntimeError("incompatible checkpoint: SFT rank count changed, cannot restore exact RNG state")
    restore(read_json(folder / key))
