"""Unbiased pass@k (Chen et al. 2021; the estimator OLMES uses): 1 - C(n-c, k) / C(n, k)."""
from __future__ import annotations

from math import comb


def pass_at_k(n, c, k):
    if k > n:
        raise ValueError(f"k={k} > n={n}")
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def table(rows, ks, subset=None):
    """rows: {"pid", "seed", "correct": [bool]}. Mean over problems per seed, then mean over seeds (percent).
    Returns {"k": {"mean": .., "per_seed": {seed: ..}}, "n_problems": ..}."""
    by_seed = {}
    for r in rows:
        if subset is not None and r["pid"] not in subset:
            continue
        by_seed.setdefault(r["seed"], []).append(r)
    out = {"n_problems": len({r["pid"] for rs in by_seed.values() for r in rs}), "seeds": sorted(by_seed)}
    for k in ks:
        per = {}
        for s, rs in by_seed.items():
            per[s] = 100.0 * sum(pass_at_k(len(r["correct"]), sum(r["correct"]), k) for r in rs) / len(rs)
        out[str(k)] = {"mean": sum(per.values()) / len(per) if per else float("nan"), "per_seed": per}
    return out


def per_problem(rows, k, subset=None):
    """{pid: mean over seeds of pass@k} (percent), the unit the bootstrap resamples."""
    acc = {}
    for r in rows:
        if subset is not None and r["pid"] not in subset:
            continue
        acc.setdefault(r["pid"], []).append(pass_at_k(len(r["correct"]), sum(r["correct"]), k))
    return {p: 100.0 * sum(v) / len(v) for p, v in acc.items()}
