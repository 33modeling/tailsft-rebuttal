"""Data of the study, built once on the cluster by the prep task (CPU; downloads through the mirror order of
models.resolve; pinned revisions below). Everything goes to $WORK/data.

SFT (arXiv 2608.25756, Appendix D.1.2): OpenMathInstruct-2 train_1M shards, problem_source in {math, augmented_math},
exact-match decontamination against MATH-500 problem strings, rows whose problem + solution exceed 2048 tokens
(OLMo-3 tokenizer) dropped, a 350,000-example subset stratified by problem_source, split 95/5 stratified
(paper: 332,500 / 17,500; train 326,725 augmented_math + 5,775 math). The paper does not give the sampling seed; we
use 42 (the seed it states for the code data) and record the counts in data/omi/manifest.json.
GRPO (D.2.1): MATH-lighteval (now SevenAIGmbH/MATH-lighteval; train + test, the only way to reach the paper's
11,396 + 600 prompts) minus MATH-500 problems (exact match) and exact duplicate problems; 600 validation prompts
drawn with seed 42; gold = last \\boxed{} of the reference solution.
Evaluation: MATH-500 (500, Level-5 subset 134), AIME 2022-2025 (allenai/aime-2022-2025, 120), OMEGA-500
(saumyamalik/omega-500, user message as given)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from . import prompts, storage
from .grader import parse_answer
from .resume import Interrupted, read_json, write_json

BASE_MODEL = ("allenai/Olmo-3-1025-7B", "a81bae42db3975be1671e27b9c9a56da1a9f980f")
PILOT_MODEL = ("allenai/Olmo-3-7B-Instruct-SFT", "e1452fc572d51966ff4aaeb25118b891eb93e549")
SOURCES = {
    "omi": ("nvidia/OpenMathInstruct-2", "469216e3f46f4dacf476b382e192485ea51a143e",
            [f"data/train_1M-0000{i}-of-00003.parquet" for i in range(3)]),
    "math500": ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", ["test.jsonl"]),
    "lighteval": ("SevenAIGmbH/MATH-lighteval", "0530c78699ea5e8eb5530600900e1f328b48acad",
                  ["data/train-00000-of-00001.parquet", "data/test-00000-of-00001.parquet"]),
    "aime": ("allenai/aime-2022-2025", "73e1eba765ad5847cdb5d1e2e7aaf7b22b585798", ["data/train-00000-of-00001.parquet"]),
    "omega": ("saumyamalik/omega-500", "d457281b52de23027077268e4f4cba0fa65ed0f6", ["data/train-00000-of-00001.parquet"]),
}
OMI_SOURCES = ("augmented_math", "math")
MAX_PROBLEM_SOLUTION_TOKENS = 2048
SUBSET, VAL_FRACTION, SEED = 350_000, 0.05, 42
GRPO_VAL = 600


def data_dir(work):
    return Path(work) / "data"


def download(key, endpoints=None):
    """Local paths of the pinned files of SOURCES[key], mirror first."""
    from .models import fetch
    repo, rev, files = SOURCES[key]
    endpoints = endpoints or os.environ.get("TAILSFT_REBUTTAL_HF_ENDPOINTS", "https://hf-mirror.com https://huggingface.co").split()
    out, errors = [], []
    for f in files:
        for ep in endpoints:
            try:
                out.append(Path(fetch("hf_hub_download", repo, filename=f, repo_type="dataset", revision=rev, endpoint=ep)))
                break
            except Interrupted:
                raise
            except Exception as e:  # next mirror
                storage.reraise(e)
                errors.append(f"{ep} {f}: {e}")
        else:
            raise RuntimeError(f"cannot get {repo}: " + "; ".join(errors[-2:]))
    return out


def read_rows(paths):
    rows = []
    for p in paths:
        if str(p).endswith(".jsonl"):
            rows += [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
        else:
            import pyarrow.parquet as pq
            rows += pq.read_table(p).to_pylist()
    return rows


def norm(problem):
    return " ".join(str(problem).split())


def stratified_sample(sources, size, val_fraction, seed):
    """sources: list of labels (one per candidate row). Returns (train idx, val idx), stratified by label, sorted."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(sources)
    total = len(labels)
    if size > total:
        raise ValueError(f"only {total} candidate rows for a {size}-row subset")
    train, val = [], []
    groups = sorted(set(labels.tolist()))
    want = {g: int(round(size * (labels == g).sum() / total)) for g in groups}
    want[groups[-1]] += size - sum(want.values())
    for g in groups:
        idx = np.flatnonzero(labels == g)
        pick = rng.permutation(idx)[:want[g]]
        nv = int(round(len(pick) * val_fraction))
        val += pick[:nv].tolist(); train += pick[nv:].tolist()
    return sorted(train), sorted(val)


def build_omi(rows, math500_problems, lengths, *, size=SUBSET, val_fraction=VAL_FRACTION, seed=SEED):
    """rows: OMI rows; lengths(problems, solutions) -> [problem tokens + solution tokens].
    Returns (train rows, val rows, counts)."""
    banned = {norm(p) for p in math500_problems}
    counts = {"read": len(rows), "kept_source": 0, "decontaminated": 0, "too_long": 0}
    pool = []
    for r in rows:
        if r["problem_source"] not in OMI_SOURCES:
            continue
        counts["kept_source"] += 1
        if norm(r["problem"]) in banned:
            counts["decontaminated"] += 1
            continue
        pool.append(r)
    n = lengths([r["problem"] for r in pool], [r["generated_solution"] for r in pool])
    cand = [r for r, k in zip(pool, n) if k <= MAX_PROBLEM_SOLUTION_TOKENS]
    counts["too_long"] = len(pool) - len(cand)
    counts["candidates"] = len(cand)
    tr, va = stratified_sample([r["problem_source"] for r in cand], size, val_fraction, seed)
    pick = lambda idx: [{"id": i, "problem": cand[i]["problem"], "solution": cand[i]["generated_solution"],
                         "answer": cand[i]["expected_answer"], "source": cand[i]["problem_source"]} for i in idx]
    train, val = pick(tr), pick(va)
    for name, part in (("train", train), ("val", val)):
        for s in OMI_SOURCES:
            counts[f"{name}_{s}"] = sum(r["source"] == s for r in part)
    return train, val, counts


def build_grpo(rows, math500_problems, *, n_val=GRPO_VAL, seed=SEED):
    banned = {norm(p) for p in math500_problems}
    seen, keep, counts = set(), [], {"read": len(rows), "math500": 0, "duplicate": 0, "no_gold": 0}
    for r in rows:
        key = norm(r["problem"])
        if key in banned:
            counts["math500"] += 1; continue
        if key in seen:
            counts["duplicate"] += 1; continue
        gold = parse_answer(r["solution"])
        if gold is None:
            counts["no_gold"] += 1; continue
        seen.add(key)
        keep.append({"problem": r["problem"], "answer": gold, "level": r.get("level"), "type": r.get("type")})
    order = np.random.default_rng(seed).permutation(len(keep))
    val = [keep[i] for i in sorted(order[:n_val])]
    train = [keep[i] for i in sorted(order[n_val:])]
    counts.update(train=len(train), val=len(val))
    return train, val, counts


def eval_sets(math500, aime, omega):
    """{bench: [{"pid", "user", "gold", "level"}]} with the user message already formatted."""
    out = {"m500": [{"pid": i, "user": prompts.user_message(r["problem"]), "gold": str(r["answer"]), "level": int(r["level"]),
                     "unique_id": r.get("unique_id")} for i, r in enumerate(math500)],
           "aime": [{"pid": i, "user": prompts.user_message(r["problem"]), "gold": str(r["answer"]), "year": str(r.get("year"))}
                    for i, r in enumerate(aime)]}
    om = []
    for i, r in enumerate(omega):
        msgs = r["messages"]
        if isinstance(msgs, str):
            import ast
            msgs = ast.literal_eval(msgs)
        user = [m for m in msgs if m["role"] == "user"][-1]["content"]
        if prompts.INSTRUCTION not in user:
            user = prompts.user_message(user)
        om.append({"pid": i, "user": user, "gold": str(r["ground_truth"]), "family": r.get("family")})
    out["omega"] = om
    return out


def prompts_changed(work):
    """True when $WORK/data was built with another prompt format than the code now has (False without data)."""
    done = read_json(data_dir(work) / "DONE.json")
    return bool(done) and done.get("prompts") != prompts.fingerprint()


def tokenize_examples(tokenizer, rows, batch=2048):
    """Flat int32 token array, int64 offsets, int32 prompt lengths (loss starts at prompt length)."""
    ids, offsets, plen = [], [0], []
    pt = prompts.prompt_text
    for s in range(0, len(rows), batch):
        part = rows[s:s + batch]
        P = tokenizer([pt(tokenizer, prompts.user_message(r["problem"])) for r in part], add_special_tokens=False)["input_ids"]
        T = tokenizer([r["solution"] + prompts.EOS for r in part], add_special_tokens=False)["input_ids"]
        for p, t in zip(P, T):
            ids.extend(p + t); plen.append(len(p)); offsets.append(offsets[-1] + len(p) + len(t))
    return np.asarray(ids, dtype=np.int32), np.asarray(offsets, dtype=np.int64), np.asarray(plen, dtype=np.int32)


class Examples:
    """Tokenized SFT examples (data/omi/train_tok.npz) and base-model CE (data/omi/init_ce.npy)."""

    def __init__(self, folder, split="train"):
        z = np.load(Path(folder) / f"{split}_tok.npz")
        self.ids, self.offsets, self.plen = z["ids"], z["offsets"], z["plen"]
        f = Path(folder) / f"{split}_init_ce.npy"
        self.init_ce = np.load(f) if f.exists() else None

    def __len__(self):
        return len(self.plen)

    def get(self, i):
        a, b = self.offsets[i], self.offsets[i + 1]
        return self.ids[a:b], int(self.plen[i])


def prep(work, log=print):
    """The prep task. Idempotent: writes data/DONE.json last."""
    from transformers import AutoTokenizer
    from .models import resolve
    d = data_dir(work)
    (d / "omi").mkdir(parents=True, exist_ok=True); (d / "grpo").mkdir(exist_ok=True); (d / "eval").mkdir(exist_ok=True)
    tok_dir = resolve(BASE_MODEL[0], BASE_MODEL[1], allow_patterns=["*.json", "*.txt"])
    tok = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)
    math500 = read_rows(download("math500"))
    problems500 = [r["problem"] for r in math500]
    log(f"prep: MATH-500 {len(math500)} rows")
    omi = read_rows(download("omi"))
    log(f"prep: OMI train_1M {len(omi)} rows")

    def lengths(ps, ss, batch=4096):
        out = []
        for i in range(0, len(ps), batch):
            a = tok(ps[i:i + batch], add_special_tokens=False)["input_ids"]
            b = tok(ss[i:i + batch], add_special_tokens=False)["input_ids"]
            out += [len(x) + len(y) for x, y in zip(a, b)]
        return out
    train, val, counts = build_omi(omi, problems500, lengths)
    del omi
    for name, part in (("train", train), ("val", val)):
        with open(d / "omi" / f"{name}.jsonl", "w") as h:
            h.writelines(json.dumps(r) + "\n" for r in part)
        ids, off, pl = tokenize_examples(tok, part)
        np.savez(d / "omi" / f"{name}_tok.npz", ids=ids, offsets=off, plen=pl)
        counts[f"{name}_target_tokens"] = int((np.diff(off) - pl).sum())
        counts[f"{name}_max_len"] = int(np.diff(off).max())
    write_json(d / "omi" / "manifest.json", {"source": SOURCES["omi"][:2], "seed": SEED, **counts})
    log(f"prep: OMI {counts}")
    gtrain, gval, gcounts = build_grpo(read_rows(download("lighteval")), problems500)
    for name, part in (("train", gtrain), ("val", gval)):
        with open(d / "grpo" / f"{name}.jsonl", "w") as h:
            h.writelines(json.dumps(r) + "\n" for r in part)
    write_json(d / "grpo" / "manifest.json", {"source": SOURCES["lighteval"][:2], "seed": SEED, **gcounts})
    log(f"prep: GRPO {gcounts}")
    sets = eval_sets(math500, read_rows(download("aime")), read_rows(download("omega")))
    for name, part in sets.items():
        with open(d / "eval" / f"{name}.jsonl", "w") as h:
            h.writelines(json.dumps(r) + "\n" for r in part)
    sizes = {k: len(v) for k, v in sets.items()}
    sizes["m500_level5"] = sum(r["level"] == 5 for r in sets["m500"])
    if sizes != {"m500": 500, "aime": 120, "omega": 500, "m500_level5": 134}:
        raise RuntimeError(f"evaluation sets differ from the paper's sizes: {sizes}")
    digest = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted((d / "eval").glob("*.jsonl"))}
    write_json(d / "DONE.json", {"omi": counts, "grpo": gcounts, "eval": sizes, "eval_sha256": digest,
                                "prompts": prompts.fingerprint()})
    return counts
