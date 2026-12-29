"""Evaluation task: generate with vLLM on every GPU of the node (gen.py children, data parallel), then grade and
summarize. Protocols (arXiv 2608.25756, Appendix D.1.2 "Evaluation protocol", D.2.1) are in study.BENCHES.

Model keys: base | pilot | sft:<run> | sft:<run>@<fraction> | grpo:<run>@sel | grpo:<run>@last | grpo:<run>@all
(every exported GRPO checkpoint, for the training curves). Rows = (problem, evaluation seed); a row holds all n
samples. Generation is resumable per row; grading is redone from the saved raw text when needed.
A saved row is used again only when it was made under the same setting (prompts, sampling, model), and a saved score only
when the same grader made it; older rows stay in the files and are not read."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

from . import children, gate, grader, lease, passk, prompts, study
from .grader import grade_many, parse_answer
from .resume import append, read_json, read_lines, write_json


def model_dir(work, name):
    return Path(work) / "models" / name


def exported(path):
    from .export import valid_export
    return valid_export(path)


def resolve_models(work, runs, key):
    """[(key, path)] for a model key; raises when an input is missing."""
    from .data import BASE_MODEL, PILOT_MODEL
    from .models import resolve
    if key == "base":
        return [("base", str(resolve(*BASE_MODEL)))]
    if key == "pilot":
        return [("pilot", str(resolve(*PILOT_MODEL)))]
    kind, _, rest = key.partition(":")
    run, _, at = rest.partition("@")
    if kind == "sft":
        name = f"sft-{run}-" + ("final" if not at else f"f{at}")
        path = model_dir(work, name)
        if not exported(path):
            raise RuntimeError(f"{key}: no exported model at {path}")
        return [(name, str(path))]
    if kind == "grpo":
        from .export import valid_export
        done = (read_json(Path(runs) / "grpo" / run / "COMPLETE.json") or {}).get("result")   # written by tasks.run
        if not done:
            raise RuntimeError(f"{key}: GRPO run {run} has not finished")
        steps = {"sel": [done["selected_step"]], "last": [done["last_step"]], "all": done["exported_steps"]}[at]
        out = []
        for s in steps:
            path = model_dir(work, f"grpo-{run}-u{s}")
            if not valid_export(path, step=s):
                raise RuntimeError(f"{key}: no exported model at {path}")
            out.append((f"grpo-{run}-u{s}", str(path)))
        return out
    raise ValueError(f"unknown model key {key}")


def problems(work, bench):
    b = study.BENCHES[bench]
    rows = [json.loads(l) for l in (Path(work) / "data" / "eval" / f"{b['file']}.jsonl").read_text().splitlines() if l.strip()]
    if b.get("level") is not None:
        rows = [r for r in rows if r.get("level") == b["level"]]
    if b.get("first") is not None:
        import numpy as np
        order = np.random.default_rng(b.get("order_seed", 0)).permutation(len(rows))
        rows = [rows[i] for i in sorted(order[:b["first"]])]
    return rows


def sampling(task):
    b = dict(study.BENCHES[task["bench"]])
    if task.get("temperature") is not None:
        b["temperature"] = task["temperature"]
    return b


def setting(key, path, rows, b):
    """Hash of everything that decides the answers of one model in this task: the user messages, the prompt format, the
    sampling protocol and the model (its export record, or the pinned hub revision)."""
    from .data import BASE_MODEL, PILOT_MODEL
    export = Path(path) / "EXPORT.json"
    model = {"base": list(BASE_MODEL), "pilot": list(PILOT_MODEL)}.get(key) or [key, export.read_text()]
    what = [model, prompts.fingerprint(), [[r["pid"], r["seed"], r["user"]] for r in rows],
            {k: v for k, v in b.items() if k != "chunk_requests"}]
    return hashlib.sha256(json.dumps(what, sort_keys=True).encode()).hexdigest()[:16]


def saved(out_dir, key, made_under):
    rows = []
    for f in sorted((Path(out_dir) / key).glob("shard-*.jsonl")):
        rows += read_lines(f)
    seen, out = set(), []
    for r in rows:
        k = (r["pid"], r["seed"])
        if r.get("setting") != made_under:
            continue
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def summarize(scored, probs, b):
    ks = [k for k in study.KS if k <= b["n"]]
    subsets = {"all": None}
    if b["file"] == "m500" and b.get("level") is None:
        subsets["L5"] = {p["pid"] for p in probs if p.get("level") == 5}
    flat = [(t, f, n) for r in scored for t, f, n in zip(r["texts"], r["finish"], r["ntok"])]
    return {"tables": {name: passk.table(scored, ks, sub) for name, sub in subsets.items()},
            "samples": len(flat),
            "boxed_rate": sum(parse_answer(t) is not None for t, _, _ in flat) / max(1, len(flat)),
            "length_stop_rate": sum(f == "length" for _, f, _ in flat) / max(1, len(flat)),
            "mean_tokens": sum(n for _, _, n in flat) / max(1, len(flat))}


def run(work, runs, task, code, progress):
    folder = Path(runs) / task["id"]
    b = sampling(task)
    from . import data
    if data.prompts_changed(work):
        if not task.get("gate"):
            raise RuntimeError("the prompt format changed after the data was built and the pilot passed: rows of two "
                               "formats must not be mixed; use the code version of this WORK, or a new WORK")
        # Every other reader of $WORK/data waits for the pilot, so the pilot can rebuild it after a prompt fix.
        data.prep(work, log=lambda m: print(m, flush=True))
    probs = problems(work, task["bench"])
    gold = {p["pid"]: p["gold"] for p in probs}
    rows = [{"pid": p["pid"], "seed": s, "user": p["user"]} for s in b["seeds"] for p in probs]
    models = resolve_models(work, runs, task["model"])
    out_dir = folder / "gen"
    total = len(rows) * len(models)
    made = {k: setting(k, p, rows, b) for k, p in models}
    count = lambda: sum(len(saved(out_dir, k, made[k])) for k, _ in models)
    progress(total=total, done=count())
    with children.StopOnSignal(folder):
        for key, path in models:
            if len(saved(out_dir, key, made[key])) >= len(rows):
                continue
            spec = folder / f"spec-{key}.json"
            write_json(spec, {"models": [{"key": key, "path": path, "setting": made[key]}], "rows": rows, "sampling": b,
                              "out_dir": str(out_dir), "folder": str(folder)})
            gpus = children.gpu_ids()
            if not gpus:
                raise RuntimeError("no GPU visible")
            import os
            jobs = [(f"gen-{key}-{i}", [sys.executable, "-m", "tailsft_rebuttal.gen", "--spec", spec, "--shard", i, "--of", len(gpus)],
                     dict(os.environ, CUDA_VISIBLE_DEVICES=g)) for i, g in enumerate(gpus)]
            children.run(jobs, folder, grace=900, poll=10, on_poll=lambda: progress(total=total, done=count()))
    progress(total=total, done=count())
    results = {}
    for key, _ in models:
        gens = saved(out_dir, key, made[key])
        if len(gens) < len(rows):
            raise RuntimeError(f"{task['id']} {key}: {len(gens)} of {len(rows)} rows generated")
        scored_path = folder / "scored" / f"{key}.jsonl"
        scored = [r for r in read_lines(scored_path) if (r.get("setting"), r.get("grader")) == (made[key], grader.version())]
        if len(scored) < len(gens):
            pairs = [(gold[r["pid"]], t) for r in gens for t in r["texts"]]
            log = lambda i, pr: append(folder / "verify-timeouts.jsonl", [{"at": time.time(), "model": key, "gold": pr[0], "tail": pr[1][-400:]}])
            ok = grade_many(pairs, on_timeout=log)
            lease.check()
            scored, k = [], 0
            for r in gens:
                n = len(r["texts"])
                scored.append({**r, "correct": ok[k:k + n], "grader": grader.version()}); k += n
            scored_path.unlink(missing_ok=True)
            append(scored_path, scored)
        results[key] = summarize(scored, probs, b)
        if task.get("gate"):
            flat = [{"ok": parse_answer(t) is not None, "raw": t[-300:]} for r in scored for t in r["texts"]]
            stop = gate.early_stop(flat, task["gate"]["min_ok"])
            if stop or results[key]["boxed_rate"] < task["gate"]["min_ok"]:
                raise gate.GateStop(stop or f"boxed answer in {results[key]['boxed_rate']:.1%} of pilot samples < {task['gate']['min_ok']:.0%}")
    lease.check()
    write_json(folder / "summary.json", {"task": task, "sampling": b, "models": results, "code": code})
    return results
