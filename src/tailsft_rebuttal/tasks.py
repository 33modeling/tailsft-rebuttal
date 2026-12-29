"""작업 정의와 실행. 실제 작업 종류(prep·init_ce·sft·eval·grpo)는 run() 이 각 모듈로 보낸다(docs/DESIGN.md).
example·example_parse 는 템플릿 시험(tests/fixtures/template_experiment.json)용으로 남겨 둔다.
 각 작업은 runs/<id>/ 에 results.jsonl(행), progress.json(움직이는 숫자·시작 횟수), 끝나면 COMPLETE.json.
완료 표시는 작업 자신이 쓰는 COMPLETE.json 뿐(sft-diffusion-rl AGENTS.md 4절). example·example_parse 는 CPU 시험용 보기다:
실제 작업(모델 생성·채점)으로 바꾸되 같은 모양(Saver·progress·gate)을 지킨다."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

from . import checkpoints, gate, lease, operations, storage
from .resume import Interrupted, Saver, read_json, read_lines, unique, write_json

PREFIX = "TAILSFT_REBUTTAL"


REAL_KINDS = ("prep", "init_ce", "sft", "eval", "grpo")


def load_config(path):
    cfg = json.loads(Path(path).read_text())
    if "study" in cfg:
        from . import study
        cfg["tasks"] = study.build(cfg["study"])
    return cfg


def task_dir(runs, task):
    return Path(runs) / task["id"]


SFT_ELSEWHERE = ("model", "data", "export_dir", "ckpt_minutes")    # where and how it ran, not what was trained


def _sft_names(task):
    return [f"sft-{task['name']}-" + ("final" if f == 1.0 else f"f{f}") for f in task["sft"]["export_fracs"]]


def _sft_changed(task, models, result):
    spec, out = {**task["sft"], "name": task["name"]}, []
    for name in _sft_names(task):          # the settings an export was trained with; exports of every version have them
        info = read_json(models / name / "EXPORT.json")
        saved = info.get("spec") if isinstance(info, dict) else None
        if isinstance(saved, dict):
            out += [f"{k}: {saved[k]} -> {spec[k]}" for k in sorted(saved.keys() & spec.keys() - set(SFT_ELSEWHERE)) if saved[k] != spec[k]]
    if not out and result.get("setting", checkpoints.signature(spec)) != checkpoints.signature(spec):
        out.append("SFT settings")
    return "; ".join(dict.fromkeys(out))


def changed(runs, task):
    """What a finished result was made with that differs from this code, or an empty string. Such a result is kept and not
    counted. A record of older code that does not name its settings is not a different one."""
    folder = task_dir(runs, task)
    done = read_json(folder / "COMPLETE.json")
    result = done.get("result") if isinstance(done, dict) and done.get("at") else None
    if not isinstance(result, dict) or not result:
        return ""
    if task["kind"] == "sft":
        return _sft_changed(task, Path(runs).parent / "models", result)
    if task["kind"] == "grpo":
        return "GRPO settings" if result.get("setting", checkpoints.fingerprint(task)) != checkpoints.fingerprint(task) else ""
    if task["kind"] == "eval":
        from . import evaluate
        summary = read_json(folder / "summary.json")
        return evaluate.changed(summary, task) if isinstance(summary, dict) else ""
    return ""


def is_done(runs, task):
    folder = task_dir(runs, task)
    done = read_json(folder / "COMPLETE.json")
    if not isinstance(done, dict) or not done.get("at"):
        return False
    if task["kind"] not in REAL_KINDS:
        return done.get("rows") == task.get("rows")
    result = done.get("result")
    if not isinstance(result, dict) or not result:
        return False
    models = Path(runs).parent / "models"
    if task["kind"] == "grpo":
        from .grpo import complete_result
        return complete_result(folder, task, models, result)
    if task["kind"] == "eval":
        from .evaluate import complete
        return complete(folder, task, result)
    if task["kind"] == "sft":
        from .export import valid_export
        names = _sft_names(task)
        try:
            if (result.get("exports") != names or not all(valid_export(models / name) for name in names)
                    or _sft_changed(task, models, result)):
                return False
            if "setting" not in result:      # written before results named their settings: stays valid
                return True
            return (result.get("history") == checkpoints.file_id(folder / "steps.jsonl")
                    and result.get("plan") == read_json(folder / "plan.json")
                    and result["plan"]["total_steps"] == read_json(folder / "DONE.json")["steps"])
        except (KeyError, TypeError, OSError) as error:
            storage.reraise(error)
            return False
    if task["kind"] == "init_ce":
        out = models.parent / "data/omi/train_init_ce.npy"
        try:
            return out.is_file() if "file" not in result else result["file"] == checkpoints.file_id(out)
        except OSError as error:
            storage.reraise(error)
            return False
    return read_json(models.parent / "data/DONE.json") == result


def blocked(runs, task, by_id):
    return any(not is_done(runs, by_id[a]) for a in task.get("after", []))


def _record(folder):
    """progress.json without fields of a wrong type: a damaged record must not fail the task."""
    prog = read_json(folder / "progress.json")
    prog = dict(prog) if isinstance(prog, dict) else {}
    for key in ("done", "total", "starts"):
        if key in prog and (type(prog[key]) not in (int, float) or not math.isfinite(prog[key])):
            del prog[key]
    if not isinstance(prog.get("done_at_starts", []), list):
        del prog["done_at_starts"]
    return prog


def _start(folder, task, code):
    prog = _record(folder)
    done = len(unique(read_lines(folder / "results.jsonl")))
    prog.update(total=task["rows"], done=done, code=code, starts=prog.get("starts", 0) + 1,
                done_at_starts=(prog.get("done_at_starts", []) + [done])[-10:], last_start=time.time())
    write_json(folder / "progress.json", prog)
    return prog


def _progress(folder):
    prog = _record(folder)
    prog["done"] = len(unique(read_lines(folder / "results.jsonl")))
    prog["updated"] = time.time()
    write_json(folder / "progress.json", prog)
    operations.observe(prog)


def _step_sleep():
    return float(os.environ.get(f"{PREFIX}_STEP_SLEEP", "0"))


def fake_answer(task, i):
    """보기용 '모델 출력'. 실제 작업에서는 모델이 쓴 원문(raw)이 들어간다."""
    h = int(hashlib.sha256(f"{task['id']}:{i}".encode()).hexdigest(), 16)
    good = (h % 1000) / 1000 < task.get("pass_rate", 1.0)
    return f"Answer: {h % 97}" if good else ["answer is", "Answer: ", "<eos>"][h % 3]


def parse(raw):
    m = re.fullmatch(r"Answer: (\d+)", raw.strip())
    return (True, "", int(m.group(1))) if m else (False, "format: no 'Answer: <number>'", None)


def run_example(runs, task, code):
    folder = task_dir(runs, task)
    folder.mkdir(parents=True, exist_ok=True)
    _start(folder, task, code)
    path = folder / "results.jsonl"
    rows = unique(read_lines(path))
    have = {r["i"] for r in rows}
    with Saver(path, on_flush=lambda: _progress(folder)) as saver:
        for i in range(task["rows"]):
            if i in have:
                continue
            saver.check()
            lease.check()
            if _step_sleep():
                time.sleep(_step_sleep())
            if task["kind"] == "example":
                row = {"i": i, "out": hashlib.sha256(f"{task['id']}:{i}".encode()).hexdigest()[:16]}
            elif task["kind"] == "example_parse":
                raw = fake_answer(task, i)
                ok, reason, value = parse(raw)
                row = {"i": i, "raw": raw, "ok": ok, "reason": reason, "value": value}   # 원문(raw)은 항상 저장
            else:
                raise ValueError(f"unknown task kind {task['kind']}")
            saver.add([row])
            rows.append(row)
            if "min_ok" in task:
                stop = gate.early_stop([r for r in rows if "ok" in r], task["min_ok"])
                if stop:
                    saver.flush()
                    raise gate.GateStop(stop)
    _progress(folder)
    final = unique(read_lines(path))
    if "min_ok" in task:
        kept = sum(1 for r in final if r.get("ok"))
        if kept < task["min_ok"] * len(final):
            raise gate.GateStop(f"{kept}/{len(final)} passed < required {task['min_ok']:.0%}")
    lease.check()
    write_json(folder / "COMPLETE.json", {"rows": len(final), "code": code, "at": time.time()})


def _set_progress(folder, *, saved=True, stage=None, **kw):
    lease.check()
    if stage and stage.startswith("grade/"):
        operations.observe(kw, saved=saved, stage=stage)
        return
    prog = _record(folder)
    prog.update(kw, updated=time.time())
    write_json(folder / "progress.json", prog)
    operations.observe(prog, saved=saved, stage=stage)


def _start_real(folder, task, code):
    prog = _record(folder)
    done = prog.get("done", 0)
    prog.update(total=prog.get("total", task.get("rows", 1)), done=done, code=code, starts=prog.get("starts", 0) + 1,
                done_at_starts=(prog.get("done_at_starts", []) + [done])[-10:], last_start=time.time())
    write_json(folder / "progress.json", prog)


def _last_step(log):
    try:
        with open(log, "rb") as h:
            h.seek(0, os.SEEK_END)
            h.seek(max(0, h.tell() - 65536))
            lines = h.read().decode(errors="replace").splitlines()
    except OSError:
        return 0
    for line in reversed(lines):
        try:
            return json.loads(line)["step"] + 1
        except (ValueError, KeyError):
            continue
    return 0


def _init_ce(work, runs, task, progress):
    import sys
    import numpy as np
    from . import children
    from .data import BASE_MODEL, Examples
    from .initce import merge, saved
    from .models import resolve
    folder = task_dir(runs, task)
    d = Path(work) / "data" / "omi"
    out = d / "train_init_ce.npy"
    if not out.exists():
        n = len(Examples(d))
        model = str(resolve(*BASE_MODEL))
        gpus = children.gpu_ids()
        if not gpus:
            raise RuntimeError("no GPU visible")
        count = lambda: len(saved(folder, n))
        progress(total=n, done=count())
        jobs = [(f"initce-{i}", [sys.executable, "-m", "tailsft_rebuttal.initce", "--data", d, "--model", model, "--folder", folder,
                                 "--shard", i, "--of", len(gpus)], dict(os.environ, CUDA_VISIBLE_DEVICES=g)) for i, g in enumerate(gpus)]
        with children.StopOnSignal(folder):
            children.run(jobs, folder, grace=600, poll=30, on_poll=lambda: progress(total=n, done=count()))
        ce = merge(folder, n)
        if np.isnan(ce).any():
            raise RuntimeError(f"{int(np.isnan(ce).sum())} rows without a base-model loss")
        lease.check()
        tmp = d / "train_init_ce.tmp.npy"
        np.save(tmp, ce)
        os.replace(tmp, out)
        progress(total=n, done=n)
    ce = np.load(out)
    if ce.shape != (len(Examples(d)),) or not np.isfinite(ce).all():
        raise RuntimeError("incomplete or non-finite initial CE")
    return {"rows": int(len(ce)), "mean": float(ce.mean()), "p10": float(np.percentile(ce, 10)),
            "p90": float(np.percentile(ce, 90)), "file": checkpoints.file_id(out)}


def run_torchrun(folder, argv, *, grace=1800, poll=30, on_poll=None):
    """torchrun exits 1 whenever a worker exits nonzero, also when every rank saved and exited 75 after a STOP.
    The SFT ranks write STOPPED.json just before that exit, so: exit != 0 with the file = Interrupted (resume later),
    without it = failure."""
    from . import children
    from .sft import STOPPED
    folder = Path(folder)
    marker = folder / STOPPED
    marker.unlink(missing_ok=True)
    try:
        return children.run([("torchrun", argv, dict(os.environ))], folder, grace=grace, poll=poll, on_poll=on_poll)
    except RuntimeError:
        if marker.is_file():
            raise Interrupted(f"SFT saved at step {(read_json(marker, {}) or {}).get('step')} and stopped")
        raise


def _sft_finished(folder, spec):
    """A kill can land between the final EXPORT and DONE. Reuse only a full set of matching artifacts."""
    marker = folder / "DONE.json"
    root = Path(spec["export_dir"])
    name = spec["name"]
    if not marker.exists() and not (root / f"sft-{name}-final" / "EXPORT.json").exists():
        return False
    plan = read_json(folder / "plan.json", {})
    total = plan.get("total_steps")
    if not isinstance(total, int) or total <= 0 or _last_step(folder / "steps.jsonl") != total:
        raise RuntimeError("SFT final marker without its planned sequence of updates")
    if marker.exists() and read_json(marker, {}).get("steps") != total:
        raise RuntimeError("SFT completion disagrees with the planned update count")
    if "inputs" in plan and plan["inputs"] != checkpoints.inputs(spec):
        raise RuntimeError("incompatible dataset for SFT finalization")
    for fraction in spec["export_fracs"]:
        suffix = "final" if fraction == 1.0 else f"f{fraction}"
        out = root / f"sft-{name}-{suffix}"
        info = read_json(out / "EXPORT.json", {})
        saved = info.get("spec", {})
        # The cluster may resolve the same pinned model to a different cache on a new node.
        if (info.get("run") != name or info.get("step") != round(fraction * total)
                or info.get("fraction") != fraction or any(saved.get(k) != v for k, v in spec.items()
                    if k not in SFT_ELSEWHERE)):
            raise RuntimeError(f"missing or incompatible SFT export {out.name}")
        from .export import valid_weights
        if not valid_weights(out):
            raise RuntimeError(f"incomplete SFT export {out.name}")
    try:
        checkpoints.history_digest(folder / "steps.jsonl", total, final=True)
    except ValueError as error:
        raise RuntimeError("incomplete SFT update log") from error
    if not marker.exists():
        lease.check()
        write_json(marker, {"steps": total, "at": time.time(), "recovered": True})
    return True


def _sft(work, runs, task, progress):
    import shutil
    import sys
    from . import children
    from .data import BASE_MODEL
    from .models import resolve
    folder = task_dir(runs, task)
    spec = {**task["sft"], "name": task["name"], "model": str(resolve(*BASE_MODEL)), "data": str(Path(work) / "data" / "omi"),
            "export_dir": str(Path(work) / "models")}
    lease.check()
    write_json(folder / "spec.json", spec)
    total = lambda: (read_json(folder / "plan.json", {}) or {}).get("total_steps", task.get("rows", 1))
    if not _sft_finished(folder, spec):
        gpus = children.gpu_ids()
        if not gpus:
            raise RuntimeError("no GPU visible")
        argv = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={len(gpus)}",
                "-m", "tailsft_rebuttal.sft", "--spec", folder / "spec.json"]
        def poll():
            latest = read_json(folder / "ckpt/latest.json", {})
            progress(total=total(), done=latest.get("step", 0), saved=bool(latest.get("files")))
            operations.observe({"done": _last_step(folder / "steps.jsonl"), "total": total()}, saved=False)

        with children.StopOnSignal(folder):
            run_torchrun(folder, argv, on_poll=poll)
        if not _sft_finished(folder, spec):
            raise RuntimeError("SFT ended without a complete final export")
    names = [f"sft-{task['name']}-" + ("final" if f == 1.0 else f"f{f}") for f in spec["export_fracs"]]
    lease.check()
    shutil.rmtree(folder / "ckpt", ignore_errors=True)
    progress(total=total(), done=total())
    return {"exports": names, "plan": read_json(folder / "plan.json"), "setting": checkpoints.signature(spec),
            "history": checkpoints.file_id(folder / "steps.jsonl")}


def run(runs, task, code):
    if task["kind"] in ("example", "example_parse"):
        return run_example(runs, task, code)
    from . import data, evaluate, grpo
    runs = Path(runs)
    work = runs.parent
    folder = task_dir(runs, task)
    folder.mkdir(parents=True, exist_ok=True)
    differs = changed(runs, task) if task["kind"] in ("sft", "grpo") else ""
    if differs:      # the trained model stays what it is; an evaluation is made again beside its saved rows
        raise RuntimeError(f"plan mismatch: this run finished under other settings ({differs}). Its result is kept; go back to "
                           "those settings or use a new WORK")
    _start_real(folder, task, code)
    progress = lambda **kw: _set_progress(folder, **kw)
    kind = task["kind"]
    if kind == "prep":
        if not (work / "data" / "DONE.json").exists():
            data.prep(work, log=lambda m: print(m, flush=True))
        result = read_json(work / "data" / "DONE.json")
        progress(total=1, done=1)
    elif kind == "init_ce":
        result = _init_ce(work, runs, task, progress)
    elif kind == "sft":
        result = _sft(work, runs, task, progress)
    elif kind == "eval":
        result = evaluate.run(work, runs, task, code, progress)
    elif kind == "grpo":
        result = grpo.run(work, runs, task, code, progress)
    else:
        raise ValueError(f"unknown task kind {kind}")
    lease.check()
    write_json(folder / "COMPLETE.json", {"code": code, "at": time.time(), "result": result}, guard=lease.check)
