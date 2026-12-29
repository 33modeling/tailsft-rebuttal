"""Reduce independent inference requests only. Never split a training update or a sample group."""
from __future__ import annotations

import gc
import sys
import time

from . import lease
from .resume import read_json, write_json


def batch_limit(path, limit):
    previous = read_json(path)
    cap = previous.get("limit") if isinstance(previous, dict) else None
    return min(limit, cap) if type(cap) is int and cap > 0 else limit


def lower_limit(error, size, path):
    text = str(error).lower()
    if size <= 1 or not (type(error).__name__ == "OutOfMemoryError"
                         or "cuda out of memory" in text or "cuda error: out of memory" in text):
        return None
    cap = size // 2
    lease.check()
    write_json(path, {"reason": "cuda_oom", "requests": size, "limit": cap, "at": time.time()})
    print(f"CUDA out of memory at {size} requests, retrying with {cap}", flush=True)
    return cap


def release_unused():
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


def batches(rows, predict, path):
    cursor = 0
    cap = batch_limit(path, len(rows))
    while cursor < len(rows):
        part = rows[cursor:cursor + cap]
        try:
            result = predict(part)
        except RuntimeError as error:
            cap = lower_limit(error, len(part), path)
            if cap is None:
                raise
        else:
            if len(result) != len(part):
                raise RuntimeError("inference batch returned an incomplete result")
            cursor += len(part)
            yield result
            continue
        # Exceptions keep the failed tensors alive until after leaving the except block.
        release_unused()
