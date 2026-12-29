"""Preregistered tests (configs/prereg.json) and the text report. Reads only finished task outputs.

Unit of a value: per problem, pass@k averaged over the evaluation seed sets; per run, the mean over problems.
Primary metric: the mean of MATH-500 Level-5 and AIME 2022-2025 pass@16 (the two benchmarks of the paper's claims).
Differences between arms are paired by training seed (the same seed gives the same data order in every arm) and by
problem; the bootstrap resamples training seeds and problems (problems of each benchmark separately).
TOST: equivalent when the 90% interval lies inside (-margin, +margin); its p-value is the larger of the two
one-sided bootstrap p-values. H1_random, H1b_current and H2_fewer_examples are one family: their "equivalent" is the
Holm-adjusted p-value < 0.05, and the unadjusted 90%-interval answer is kept as "equivalent_unadjusted"."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from . import passk, study, tasks
from .resume import read_json, read_lines

FAMILY, ALPHA = ("H1_random", "H1b_current", "H2_fewer_examples"), 0.05
PRIMARY = (("m500", "L5"), ("aime", "all"))


def level5(work):
    f = Path(work) / "data" / "eval" / "m500.jsonl"
    if not f.exists():
        return set()
    return {json.loads(l)["pid"] for l in f.read_text().splitlines() if l.strip() and json.loads(l)["level"] == 5}


def scored(runs, task_id):
    folder = Path(runs) / task_id
    summary = read_json(folder / "summary.json")
    task = summary.get("task") if isinstance(summary, dict) else None
    if (not isinstance(task, dict) or task.get("id") != task_id or task.get("kind") != "eval"
            or not tasks.is_done(runs, task)):
        return None
    return {key: read_lines(folder / "scored" / f"{key}.jsonl") for key in summary["models"]}


def values(runs, task_id, k, subset):
    """{pid: pass@k} of the single model of an evaluation task, or None when not finished."""
    s = scored(runs, task_id)
    if not s or len(s) != 1:
        return None
    return passk.per_problem(next(iter(s.values())), k, subset)


def primary(runs, tag, k, l5, temps=None):
    """[(bench, {pid: value})] for the primary metric of one run tag (e.g. 'tail-lr3e-05-s1'), or None."""
    out = []
    for bench, sub in PRIMARY:
        t = (temps or {}).get(bench)
        tid = f"eval/{tag}/{bench}" + (f"-T{t:g}" if t is not None else "")
        v = values(runs, tid, k, l5 if sub == "L5" else None)
        if v is None:
            return None
        out.append((bench, v))
    return out


def run_mean(parts):
    return float(np.mean([np.mean(list(v.values())) for _, v in parts]))


def boot_diff(a_runs, b_runs, B=10000, seed=0):
    """a_runs, b_runs: lists over training seeds (same order = paired) of primary() parts.
    Returns (mean difference, bootstrap draws)."""
    rng = np.random.default_rng(seed)
    nb = len(a_runs[0])
    pids = [sorted(a_runs[0][j][1]) for j in range(nb)]
    A = [np.array([[r[j][1][p] for p in pids[j]] for r in a_runs]) for j in range(nb)]   # seeds x problems
    Bm = [np.array([[r[j][1][p] for p in pids[j]] for r in b_runs]) for j in range(nb)]
    est = float(np.mean([A[j].mean() - Bm[j].mean() for j in range(nb)]))
    S = len(a_runs)
    draws = np.zeros(B)
    si = rng.integers(0, S, size=(B, S))
    for j in range(nb):
        P = A[j].shape[1]
        pi = rng.integers(0, P, size=(B, P))
        d = A[j] - Bm[j]                                  # paired by seed and problem
        draws += np.stack([d[si[b]][:, pi[b]].mean() for b in range(B)]) / nb
    return est, draws


def summarize_diff(est, draws, margin=None):
    lo90, hi90 = np.percentile(draws, [5, 95])
    lo95, hi95 = np.percentile(draws, [2.5, 97.5])
    out = {"diff": est, "ci90": [float(lo90), float(hi90)], "ci95": [float(lo95), float(hi95)],
           "p_greater": float((draws <= 0).mean())}
    if margin is not None:
        p_low = float((draws <= -margin).mean())
        p_high = float((draws >= margin).mean())
        out.update(margin=margin, p_tost=max(p_low, p_high), equivalent=bool(lo90 > -margin and hi90 < margin))
    return out


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = running
    return adj


def decide_family(out):
    """Holm over the registered family of three. A test without its inputs counts as p = 1, so an early report never
    adjusts for fewer than three tests."""
    adjusted = holm([out[k]["p_tost"] if k in out else 1.0 for k in FAMILY])
    for k, p in zip(FAMILY, adjusted):
        if k in out:
            out[k].update(equivalent_unadjusted=out[k]["equivalent"], p_tost_holm=p, equivalent=bool(p < ALPHA),
                          family_complete=all(x in out for x in FAMILY))


def interp_at(xs, ys, x):
    """Linear interpolation of y at x over points sorted by xs; None outside the range."""
    pts = sorted(zip(xs, ys))
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if min(x0, x1) <= x <= max(x0, x1):
            return y0 if x1 == x0 else y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return None


def tests(work, runs, cfg, prereg):
    st = cfg["study"]
    l5 = level5(work)
    lr = st["sft"]["lr"]
    seeds = st["seeds"]
    m = prereg["margin_pp"]
    tag = lambda arm, s, at=None: study.sft_id(arm, lr, s) + (f"@{at}" if at else "")
    out = {}

    def arm_runs(arm, k=16, at=None):
        rs = [primary(runs, tag(arm, s, at), k, l5) for s in seeds]
        return None if any(r is None for r in rs) else rs

    std, tail, rand, cur = (arm_runs(a) for a in ("std", "tail", "rand", "cur"))
    few = arm_runs("std", at=st["fewer_examples_fraction"])
    if std and tail:
        out["H0_sft"] = summarize_diff(*boot_diff(tail, std))
    for name, other in (("H1_random", rand), ("H1b_current", cur), ("H2_fewer_examples", few)):
        if tail and other:
            out[name] = summarize_diff(*boot_diff(tail, other), margin=m)
    decide_family(out)
    # H3: learning rate (one seed, descriptive)
    h3 = {}
    for x in st["lr_grid"] + [lr]:
        a = [primary(runs, study.sft_id("tail", x, s), 16, l5) for s in st["lr_seeds"]]
        b = [primary(runs, study.sft_id("std", x, s), 16, l5) for s in st["lr_seeds"]]
        if all(a) and all(b):
            h3[f"{x:g}"] = {"tail": float(np.mean([run_mean(r) for r in a])), "std": float(np.mean([run_mean(r) for r in b]))}
    if h3:
        out["H3_learning_rate"] = {"per_lr": h3, "best_tail": max(v["tail"] for v in h3.values()),
                                   "best_std": max(v["std"] for v in h3.values())}
    # H4: std at the temperature where its pass@1 equals tail's pass@1 (per benchmark, per seed)
    grid = st["temperature_grid"]
    base_t = {b: study.BENCHES[b]["temperature"] for b in grid}
    per_seed = []
    for s in seeds:
        d = []
        for bench, sub in PRIMARY:
            subset = l5 if sub == "L5" else None
            tt = values(runs, f"eval/{tag('tail', s)}/{bench}", 1, subset)
            t16 = values(runs, f"eval/{tag('tail', s)}/{bench}", 16, subset)
            pts = []
            for T in [base_t[bench]] + grid[bench]:
                tid = f"eval/{tag('std', s)}/{bench}" + ("" if T == base_t[bench] else f"-T{T:g}")
                v1, v16 = values(runs, tid, 1, subset), values(runs, tid, 16, subset)
                if v1 is None or v16 is None:
                    pts = None
                    break
                pts.append((np.mean(list(v1.values())), np.mean(list(v16.values()))))
            if pts is None or tt is None or t16 is None:
                d = None
                break
            y = interp_at([p for p, _ in pts], [q for _, q in pts], np.mean(list(tt.values())))
            d.append(None if y is None else y - np.mean(list(t16.values())))
        if d is not None:
            per_seed.append(d)
    if len(per_seed) == len(seeds):
        ok = [x for x in per_seed if None not in x]
        vals = [float(np.mean(x)) for x in ok]
        res = {"per_seed": per_seed, "n_in_range": len(ok)}
        if len(vals) >= 2:
            mean, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
            tcrit = {1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132}[len(vals) - 1]   # one-sided 95% t
            res.update(mean=mean, lower95=mean - tcrit * sd / math.sqrt(len(vals)), noninferior=bool(mean - tcrit * sd / math.sqrt(len(vals)) > -m))
        out["H4_temperature"] = res
    # H5: GRPO, pass@1 at the selected checkpoint and at the last
    for at in ("sel", "last"):
        g = {}
        for arm in st["grpo_arms"]:
            rs = [primary(runs, f"grpo-{arm}-s{s}@{at}", 1, l5) for s in seeds]
            g[arm] = None if any(r is None for r in rs) else rs
        if g.get("tail") and g.get("std"):
            out[f"H5_grpo_{at}_vs_std"] = summarize_diff(*boot_diff(g["tail"], g["std"]))
        if g.get("tail") and g.get("rand"):
            out[f"H5_grpo_{at}_vs_random"] = summarize_diff(*boot_diff(g["tail"], g["rand"]), margin=m)
    # seed variance (descriptive): SD over training seeds vs SD over evaluation seed sets within a run
    if std:
        out["seed_sd_std"] = {"training_seed_sd": float(np.std([run_mean(r) for r in std], ddof=1))}
    return out


def run_table(runs, cfg, l5):
    lines = []
    for t in cfg["tasks"]:
        if t["kind"] != "eval" or not tasks.is_done(runs, t):
            continue
        s = read_json(Path(runs) / t["id"] / "summary.json")
        if not s:
            continue
        for key, r in s["models"].items():
            for name, tab in r["tables"].items():
                ks = [k for k in ("1", "16") if k in tab]
                cells = "  ".join(f"p@{k} {tab[k]['mean']:6.2f}" for k in ks)
                lines.append(f"{t['id']:<44} {key[:30]:<30} {name:<4} n={tab['n_problems']:<4} {cells}  boxed {r['boxed_rate']:.3f}  len-stop {r['length_stop_rate']:.3f}")
    return lines


def report(work, runs, cfg, status_text):
    from .grpo import val_means
    prereg = json.loads((Path(__file__).resolve().parents[2] / "configs" / "prereg.json").read_text())
    lines = [status_text, "", "== data"]
    for f in ("data/DONE.json", "data/omi/manifest.json", "data/grpo/manifest.json"):
        v = read_json(Path(work) / f)
        lines.append(f"{f}: {json.dumps(v, sort_keys=True) if v else 'missing'}")
    lines += ["", "== evaluation results (percent; mean over evaluation seed sets)"] + (run_table(runs, cfg, level5(work)) or ["none yet"])
    lines += ["", "== GRPO validation (mean reward per step) and selection"]
    for t in cfg["tasks"]:
        if t["kind"] == "grpo":
            done = read_json(Path(runs) / t["id"] / "COMPLETE.json")
            from .tasks import is_done
            plan = read_json(Path(runs) / t["id"] / "validation-plan.json")
            means = (val_means(Path(runs) / t["id"] / "val", expected=plan)
                     if isinstance(plan, dict) and {"inputs", "rows"} <= plan.keys() else {})
            sel = done["result"]["selected_step"] if is_done(runs, t) else None
            lines.append(f"{t['id']}: selected {sel} " + " ".join(f"{k}:{v:.3f}" for k, v in sorted(means.items())))
            train = done["result"].get("train_reward", {}) if sel is not None else {}
            series = " ".join(f"{k}:{train[k]}" for k in sorted(train, key=int))
            lines.append(f"{t['id']}: training-batch mean reward " + (series or "not verified"))
            if sel is not None:
                heldout = done["result"].get("heldout_reward") or done["result"].get("val_mean", {})
                lines.append(f"{t['id']}: fixed held-out mean reward " +
                             " ".join(f"{k}:{heldout[k]}" for k in sorted(heldout, key=int)))
    lines += ["", "== preregistered tests (configs/prereg.json; difference = first arm minus second, percentage points)"]
    try:
        res = tests(work, runs, cfg, prereg)
    except Exception as e:  # the report must still be written
        res = {"error": repr(e)}
    for k, v in res.items():
        lines.append(f"{k}: {json.dumps(v, sort_keys=True)}")
    if not res:
        lines.append("no test has its inputs yet")
    sft_logs = []
    for t in cfg["tasks"]:
        if t["kind"] == "sft":
            plan = read_json(Path(runs) / t["id"] / "plan.json") or {}
            sft_logs.append(f"{t['id']}: total steps {plan.get('total_steps', '-')}, world {plan.get('world', '-')}")
    lines += ["", "== SFT runs"] + sft_logs
    return "\n".join(lines) + "\n"
