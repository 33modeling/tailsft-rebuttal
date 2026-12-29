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
import os
import sys
import time
from pathlib import Path

from . import checkpoints, children, gate, grader, lease, passk, prompts, storage, study
from .grader import grade_many, parse_answer
from .resume import EmergencyStop, Interrupted, append, read_json, read_lines, save_seconds, write_json
from .gen import complete_row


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


def saved(out_dir, key, made_under, *, n=None, wanted=None):
    rows = []
    for f in sorted((Path(out_dir) / key).glob("shard-*.jsonl")):
        rows += read_lines(f)
    seen, out = {}, []
    for r in rows:
        if n is not None and not complete_row(r, n):
            continue
        k = (r["pid"], r["seed"])
        if r.get("setting") != made_under or (wanted is not None and k not in wanted):
            continue
        if k not in seen:
            seen[k] = r
            out.append(r)
        elif seen[k] != r:
            raise RuntimeError(f"conflicting generations for {key}, problem/seed {k}")
    return out


def score_rows(folder, key, gens, gold, n, progress):
    """Keep completed (problem, seed) groups across grading stops. Publish a complete ordered file atomically."""
    target = folder / "scored" / f"{key}.jsonl"
    journal = target.with_suffix(".pending")
    by_id = {(g["pid"], g["seed"]): g for g in gens}
    if len(by_id) != len(gens):
        raise RuntimeError("duplicate generation identifiers during grading")
    version, verified = grader.version(), {}
    existing = read_lines(target)
    for records in (existing, read_lines(journal)):
        for row in records:
            if not complete_row(row, n) or row.get("grader") != version:
                continue
            pair = row["pid"], row["seed"]
            correct = row.get("correct")
            if (pair in by_id and isinstance(correct, list) and len(correct) == n
                    and all(type(v) is bool for v in correct)
                    and all(row.get(k) == v for k, v in by_id[pair].items())):
                if verified.setdefault(pair, row) != row:
                    raise RuntimeError(f"conflicting grades for {key}, problem/seed {pair}")
    left = [g for pair, g in by_id.items() if pair not in verified]
    chunk = max(1, 512 // n)
    with EmergencyStop() as stop:
        while left:
            lease.check()
            if stop.signal or children.should_stop(folder):
                raise Interrupted(stop.signal or "STOP")
            batch = left[:chunk]
            pairs = [(gold[r["pid"]], t) for r in batch for t in r["texts"]]
            log = lambda i, pr: append(folder / "verify-timeouts.jsonl", [{"at": time.time(), "model": key,
                                                                          "gold": pr[0], "tail": pr[1][-400:]}])
            began = time.monotonic()
            ok = grade_many(pairs, on_timeout=log)
            elapsed = time.monotonic() - began
            if len(ok) != len(pairs) or any(type(x) is not bool for x in ok):
                raise RuntimeError("incomplete grading batch")
            scored = [{**r, "correct": ok[i*n:(i+1)*n], "grader": version} for i, r in enumerate(batch)]
            lease.check()
            began = time.monotonic()
            append(journal, scored)
            interval = save_seconds(cost=time.monotonic() - began)
            verified.update({(r["pid"], r["seed"]): r for r in scored})
            del left[:len(batch)]
            progress(stage=f"grade/{key}", total=len(gens), done=len(verified), saved=True)
            if stop.signal or children.should_stop(folder):
                raise Interrupted(stop.signal or "STOP")
            if elapsed > interval:
                chunk = max(1, int(len(batch) * interval / elapsed))
    ordered = [verified[k] for k in by_id]
    if journal.exists() or existing != ordered:
        lease.check()
        temp = target.with_suffix(f".{os.getpid()}.tmp")
        temp.unlink(missing_ok=True)
        append(temp, ordered)
        if read_lines(temp) != ordered:
            raise RuntimeError("scored rows changed during publication")
        lease.check()
        made = {(r.get("setting"), version) for r in gens}
        if any(not isinstance(r, dict) or (r.get("setting"), r.get("grader")) not in made for r in existing):
            os.replace(target, target.with_name(f"{key}-{checkpoints.file_id(target)[:12]}.jsonl"))   # of other settings: kept
        os.replace(temp, target)
        journal.unlink(missing_ok=True)
    return ordered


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
    wanted = {(r["pid"], r["seed"]) for r in rows}
    if not wanted or len(wanted) != len(rows):
        raise ValueError("empty or repeated evaluation problem/seed identifiers")
    generated = lambda k: saved(out_dir, k, made[k], n=b["n"], wanted=wanted)
    count = lambda: sum(len(generated(k)) for k, _ in models)
    progress(total=total, done=count())
    with children.StopOnSignal(folder):
        for key, path in models:
            have = {(g["pid"], g["seed"]) for g in generated(key)}
            if len(have) == len(rows):
                continue
            spec = folder / f"spec-{key}.json"
            pending = [r for r in rows if (r["pid"], r["seed"]) not in have]
            lease.check()
            write_json(spec, {"models": [{"key": key, "path": path, "setting": made[key]}], "rows": pending, "sampling": b,
                              "out_dir": str(out_dir), "folder": str(folder)})
            gpus = children.gpu_ids()
            if not gpus:
                raise RuntimeError("no GPU visible")
            jobs = [(f"gen-{key}-{i}", [sys.executable, "-m", "tailsft_rebuttal.gen", "--spec", spec, "--shard", i, "--of", len(gpus)],
                     dict(os.environ, CUDA_VISIBLE_DEVICES=g)) for i, g in enumerate(gpus)]
            children.run(jobs, folder, grace=900, poll=10, on_poll=lambda: progress(total=total, done=count()))
    progress(total=total, done=count())
    results = {}
    for key, _ in models:
        gens = generated(key)
        if len(gens) != len(rows):
            raise RuntimeError(f"{task['id']} {key}: {len(gens)} of {len(rows)} rows generated")
        scored = score_rows(folder, key, gens, gold, b["n"], progress)
        results[key] = summarize(scored, probs, b)
        if task.get("gate"):
            flat = [{"ok": parse_answer(t) is not None, "raw": t[-300:]} for r in scored for t in r["texts"]]
            stop = gate.early_stop(flat, task["gate"]["min_ok"])
            if stop or results[key]["boxed_rate"] < task["gate"]["min_ok"]:
                raise gate.GateStop(stop or f"boxed answer in {results[key]['boxed_rate']:.1%} of pilot samples < {task['gate']['min_ok']:.0%}")
    lease.check()
    old = read_json(folder / "summary.json")
    if isinstance(old, dict) and changed(old, task):      # finished under other settings before: kept beside the new one
        write_json(folder / f"summary-{checkpoints.fingerprint(old)[:12]}.json", old)
    files = {k: checkpoints.file_id(folder / "scored" / f"{k}.jsonl") for k in results}
    write_json(folder / "summary.json", {"task": task, "sampling": b, "models": results, "code": code,
                                        "rows_per_model": len(rows), "grader": grader.version(), "files": files})
    return results


def changed(summary, task):
    """What a finished evaluation was made with that differs from this code (task, sampling, grader), or an empty string. A
    summary of older code that names no grader is not a different one."""
    out = []
    for name, old, new in (("task", summary.get("task"), task), ("sampling", summary.get("sampling"), sampling(task))):
        old = old if isinstance(old, dict) else {}
        out += [f"{name} {k}: {old.get(k)} -> {new.get(k)}" for k in sorted(old.keys() | new.keys()) if old.get(k) != new.get(k)]
    if summary.get("grader", grader.version()) != grader.version():
        out.append("grader version")
    return "; ".join(out)


def complete(folder, task, result):
    summary = read_json(folder / "summary.json")
    if not isinstance(summary, dict) or summary.get("models") != result or changed(summary, task):
        return False
    b = sampling(task)
    if not {"grader", "rows_per_model", "files"} & summary.keys():     # written before scores had a digest: stays valid
        return all((folder / "scored" / f"{k}.jsonl").is_file() for k in result)
    rows = summary.get("rows_per_model")
    files = summary.get("files")
    if (summary.get("grader") != grader.version()
            or type(rows) is not int or rows <= 0 or not isinstance(files, dict) or files.keys() != result.keys()):
        return False
    try:
        return all(isinstance(r, dict) and r.get("samples") == b["n"] * rows
                   and files[k] == checkpoints.file_id(folder / "scored" / f"{k}.jsonl")
                   for k, r in result.items())
    except OSError as error:
        storage.reraise(error)
        return False
