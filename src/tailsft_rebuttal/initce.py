"""Base-model loss of every SFT training example, l_0(x) = mean cross-entropy over the target tokens under the
OLMo-3 7B base model, computed once (arXiv 2608.25756, Appendix D.1 "Example filtering": "Before training we score
every example x once with the base model, using the same tokenization and assistant-only mask as SFT").

Task: one child per GPU (python -m tailsft_rebuttal.initce ...), rows index % G == shard, length-sorted batches of at
most `--tokens` tokens, bf16 weights (the training forward runs in bf16 too). Each batch is appended to
shard-<i>.jsonl; a restart skips saved rows. The task then writes data/omi/train_init_ce.npy (float32, row order)."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from . import inference, lease
from .children import INTERRUPTED, should_stop
from .resume import EmergencyStop, append, read_lines, save_seconds


def example_ce(logits, labels):
    """logits [B, L, V], labels [B, L] (-100 = no loss) -> (sum CE [B], target tokens [B]) for next-token targets."""
    import torch
    import torch.nn.functional as F
    lg = logits[:, :-1].float()
    tg = labels[:, 1:]
    tok = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tg.reshape(-1), reduction="none", ignore_index=-100).view(tg.shape)
    mask = (tg != -100)
    return (tok * mask).sum(1), mask.sum(1)


def collate(examples, pad_id, max_len=None):
    """examples: [(ids, prompt_len)] -> input_ids, labels, attention_mask (right padding, torch long tensors)."""
    import torch
    L = max(len(ids) for ids, _ in examples)
    if max_len:
        L = min(L, max_len)
    inp = torch.full((len(examples), L), pad_id, dtype=torch.long)
    lab = torch.full((len(examples), L), -100, dtype=torch.long)
    att = torch.zeros((len(examples), L), dtype=torch.long)
    for k, (ids, plen) in enumerate(examples):
        ids = np.asarray(ids[:L], dtype=np.int64)
        n = len(ids)
        inp[k, :n] = torch.from_numpy(ids)
        att[k, :n] = 1
        if plen < n:
            lab[k, plen:n] = torch.from_numpy(ids[plen:])
    return inp, lab, att


def batches(lengths, idx, max_tokens):
    """Length-sorted batches with (longest x count) <= max_tokens."""
    idx = sorted(idx, key=lambda i: (lengths[i], i))
    out, cur = [], []
    for i in idx:
        if cur and lengths[i] * (len(cur) + 1) > max_tokens:
            out.append(cur); cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return out


def main(argv=None):
    with EmergencyStop() as stop:
        return score(argv, stop)


def score(argv, stop):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--folder", required=True)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--of", type=int, required=True)
    ap.add_argument("--tokens", type=int, default=32768)
    a = ap.parse_args(argv)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from .data import Examples
    ex = Examples(a.data)
    out = Path(a.folder) / f"shard-{a.shard}.jsonl"
    have = set(saved(a.folder, len(ex)))
    mine = [i for i in range(len(ex)) if i % a.of == a.shard and i not in have]
    print(f"shard {a.shard}: {len(mine)} rows left", flush=True)
    if not mine:
        return 0
    lengths = np.diff(ex.offsets)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
                                                 attn_implementation="sdpa", local_files_only=True).to(dev).eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    def predict(b):
        inp, lab, att = collate([ex.get(i) for i in b], pad)
        with torch.no_grad():
            logits = model(input_ids=inp.to(dev), attention_mask=att.to(dev)).logits
            s, c = example_ce(logits, lab.to(dev))
        return [{"i": int(i), "ce": float(x) / max(1, int(y)), "n": int(y)} for i, x, y in zip(b, s.tolist(), c.tolist())]

    pending, last, interval = [], time.monotonic(), save_seconds()
    for n, b in enumerate(batches(lengths, mine, a.tokens)):
        if should_stop(a.folder) or stop.signal:
            lease.check()
            append(out, pending)
            return INTERRUPTED
        for rows in inference.batches(b, predict, out.with_suffix(".batch.json")):
            pending.extend(rows)
            stopping = should_stop(a.folder) or stop.signal
            if stopping or len(pending) >= 2000 or time.monotonic() - last >= interval:
                lease.check()
                began = time.monotonic()
                append(out, pending)
                pending = []
                last = time.monotonic()
                interval = save_seconds(cost=last - began)
                print(f"shard {a.shard}: batch {n}", flush=True)
            if stopping:
                return INTERRUPTED
    lease.check()
    append(out, pending)
    return INTERRUPTED if stop.signal else 0


def saved(folder, n_rows):
    valid = {}
    for f in Path(folder).glob("shard-*.jsonl"):
        for r in read_lines(f):
            if not isinstance(r, dict) or type(r.get("i")) is not int or not 0 <= r["i"] < n_rows:
                raise RuntimeError("invalid initial CE example index")
            if (type(r.get("n")) is not int or r["n"] <= 0 or type(r.get("ce")) not in (int, float)
                    or not np.isfinite(r["ce"]) or r["ce"] < 0):
                raise RuntimeError("invalid initial CE score")
            if valid.setdefault(r["i"], (r["ce"], r["n"])) != (r["ce"], r["n"]):
                raise RuntimeError(f"conflicting initial CE for example {r['i']}")
    return valid


def merge(folder, n_rows):
    ce = np.full(n_rows, np.nan, dtype=np.float32)
    for i, (value, _) in saved(folder, n_rows).items():
        ce[i] = value
    return ce


if __name__ == "__main__":
    sys.exit(main())
