"""One generator child per GPU: python -m tailsft_rebuttal.gen --spec <json> --shard i --of G.

spec: {"models": [{"key", "path", "setting"}], "rows": [{"key", "pid", "seed", "user"}], "sampling": {...}, "out_dir", "folder"}.
Rows of this shard: index % G == i. Results are appended per chunk to out_dir/<model key>/shard-<i>.jsonl
(one line = one (pid, seed) with all n samples, raw text kept); a restart skips saved rows. Between chunks the
child checks the task's STOP file and exits 75 after saving. vLLM is imported here only (never in tests).
A row counts as saved only when it was made under the model's current "setting" (evaluate.setting)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from . import inference, lease, prompts
from .children import INTERRUPTED, should_stop
from .resume import EmergencyStop, append, read_lines, save_seconds


FAKE = "TAILSFT_REBUTTAL_FAKE_GEN"   # tests only: a stand-in for vLLM that writes deterministic answers


def _fake():
    from types import SimpleNamespace as NS

    class Tok:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [len(w) % 50 for w in text.split()]}

        def apply_chat_template(self, messages, chat_template=None, tokenize=False, add_generation_prompt=True):
            return "<user> " + messages[-1]["content"] + " <assistant>"

        unk_token_id = None

        def convert_tokens_to_ids(self, t):
            return {"<|endoftext|>": 0}.get(t)

    class LLM:
        def __init__(self, **kw):
            self.kw = kw

        def get_tokenizer(self):
            return Tok()

        def generate(self, prompts, params, use_tqdm=False):
            time.sleep(float(os.environ.get(FAKE + "_SLEEP", "0")))
            outs = []
            for p, sp in zip(prompts, params):
                cs = []
                for j in range(sp.n):
                    v = int(hashlib.sha256(f"{sp.seed}:{j}".encode()).hexdigest(), 16) % 3
                    cs.append(NS(text=f"so \\boxed{{{v}}}", finish_reason="stop", token_ids=[1, 2, 3]))
                outs.append(NS(outputs=cs))
            return outs

    def SamplingParams(**kw):
        return NS(**kw)

    def TokensPrompt(prompt_token_ids):
        return {"prompt_token_ids": prompt_token_ids}
    return LLM, SamplingParams, TokensPrompt


def request_seed(seed, pid):
    return int(hashlib.sha256(f"{seed}:{pid}".encode()).hexdigest()[:8], 16)


def shard_rows(rows, shard, of):
    return [r for k, r in enumerate(rows) if k % of == shard]


def complete_row(r, n):
    return (isinstance(r, dict) and isinstance(r.get("pid"), (int, str)) and type(r.get("seed")) is int
            and all(isinstance(r.get(k), list) and len(r[k]) == n for k in ("texts", "finish", "ntok"))
            and all(isinstance(t, str) for t in r["texts"])
            and all(f in ("stop", "length") for f in r["finish"])
            and all(type(length) is int and length >= 0 for length in r["ntok"]))


def todo(rows, done, setting=None, n=None):
    have = {(r["pid"], r["seed"]) for r in done if (n is None or complete_row(r, n)) and r.get("setting") == setting}
    return [r for r in rows if (r["pid"], r["seed"]) not in have]


def main(argv=None):
    with EmergencyStop() as stop:
        return generate(argv, stop)


def generate(argv, stop):
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--shard", type=int, required=True)
    ap.add_argument("--of", type=int, required=True)
    a = ap.parse_args(argv)
    spec = json.loads(Path(a.spec).read_text())
    folder, sp = spec["folder"], spec["sampling"]
    mine = shard_rows(spec["rows"], a.shard, a.of)
    for model in spec["models"]:
        out = Path(spec["out_dir"]) / model["key"] / f"shard-{a.shard}.jsonl"
        left = todo(mine, read_lines(out), model.get("setting"), sp["n"])
        print(f"shard {a.shard}/{a.of} model {model['key']}: {len(left)} of {len(mine)} rows left", flush=True)
        if not left:
            continue
        if should_stop(folder) or stop.signal:
            return INTERRUPTED
        if os.environ.get(FAKE):
            LLM, SamplingParams, TokensPrompt = _fake()
        else:
            from vllm import LLM, SamplingParams
            from vllm.inputs import TokensPrompt
        llm = LLM(model=model["path"], tokenizer=model["path"], dtype="bfloat16", max_model_len=sp["max_model_len"],
                  gpu_memory_utilization=0.88, seed=0, enable_prefix_caching=True)
        tok = llm.get_tokenizer()
        stop_ids = prompts.stop_token_ids(tok)
        chunk = max(1, int(os.environ.get("TAILSFT_REBUTTAL_GEN_CHUNK", sp.get("chunk_requests", 32))))
        policy = out.with_suffix(".batch.json")
        chunk = inference.batch_limit(policy, chunk)
        s = 0
        while s < len(left):
            if should_stop(folder) or stop.signal:
                return INTERRUPTED
            part = left[s:s + chunk]
            ids = [tok(prompts.prompt_text(tok, r["user"]), add_special_tokens=False)["input_ids"] for r in part]
            params = []
            for r, p in zip(part, ids):
                room = sp["max_model_len"] - len(p)
                if room <= 0:
                    raise ValueError(f"prompt of pid {r['pid']} has {len(p)} tokens, no room under {sp['max_model_len']}")
                params.append(SamplingParams(n=sp["n"], temperature=sp["temperature"], top_p=sp["top_p"],
                                             max_tokens=min(sp["max_tokens"], room), seed=request_seed(r["seed"], r["pid"]),
                                             stop_token_ids=stop_ids, skip_special_tokens=True))
            began = time.monotonic()
            retry = False
            try:
                outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in ids], params, use_tqdm=False)
            except RuntimeError as error:
                chunk = inference.lower_limit(error, len(part), policy)
                if chunk is None:
                    raise
                retry = True
            if retry:
                inference.release_unused()
                continue
            elapsed = time.monotonic() - began
            if outs is None or len(outs) != len(part) or any(len(o.outputs) != sp["n"] for o in outs):
                raise RuntimeError("generation batch ended before all requested samples arrived")
            lease.check()
            began = time.monotonic()
            append(out, [{"pid": r["pid"], "seed": r["seed"], "setting": model.get("setting"), "prompt_tokens": len(p),
                          "texts": [c.text for c in o.outputs], "finish": [c.finish_reason for c in o.outputs],
                          "ntok": [len(c.token_ids) for c in o.outputs]} for r, p, o in zip(part, ids, outs)])
            del outs
            print(f"shard {a.shard} model {model['key']}: {s + len(part)}/{len(left)}", flush=True)
            s += len(part)
            interval = save_seconds(cost=time.monotonic() - began)
            if elapsed > interval:
                chunk = max(1, int(len(part) * interval / elapsed))
            if stop.signal:
                return INTERRUPTED
        del llm
        import gc
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
