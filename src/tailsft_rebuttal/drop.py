"""Which examples of a selection batch are left out of the loss (TailSFT, Malladi et al. 2026, arXiv 2608.25756,
Appendix D.1 "Example filtering") and the controls of this study.

Selection batch = the W x b examples of one forward pass over all data-parallel ranks (math: W = 8, b = 2 -> 16).
Number left out at optimizer step s of S: round_half_up(W b f_s) with
    static  f_s = f
    ramp    f_s = f * s / (S - 1)      ("raises the fraction linearly from 0 at the first step to f at the last")
Rules (every rule leaves out the same number of examples at the same step):
    none     nothing (standard SFT)
    tail     TailSFT: the smallest margins m = l_t - l_0 (current minus base-model mean target CE)
    current  the smallest current mean CE l_t (no base-model reference)
    random   uniformly at random, drawn from (run seed, micro-step) so a resumed run draws the same examples
Ties are broken by position in the selection batch, so every rank computes the same mask."""
from __future__ import annotations

import math

import numpy as np

RULES = ("none", "tail", "current", "random")
SCHEDULES = ("static", "ramp")


def fraction(step, total_steps, f, schedule):
    if schedule == "static":
        return float(f)
    if schedule == "ramp":
        return float(f) * (step / (total_steps - 1) if total_steps > 1 else 1.0)
    raise ValueError(f"unknown schedule {schedule}")


def n_drop(step, total_steps, f, schedule, batch):
    """round half up, as the paper's nearest-integer bracket; never all examples."""
    n = math.floor(batch * fraction(step, total_steps, f, schedule) + 0.5)
    return max(0, min(n, batch - 1))


def keep_mask(rule, current, base, n, *, seed=0, micro_step=0):
    """current, base: per-example mean target CE over the selection batch (same order on every rank).
    Returns a bool array, False = left out of the loss."""
    current = np.asarray(current, dtype=np.float64)
    k = len(current)
    keep = np.ones(k, dtype=bool)
    if rule == "none" or n <= 0:
        return keep
    if rule == "tail":
        score = current - np.asarray(base, dtype=np.float64)
    elif rule == "current":
        score = current
    elif rule == "random":
        rng = np.random.default_rng([int(seed), 7, int(micro_step)])
        keep[rng.choice(k, size=n, replace=False)] = False
        return keep
    else:
        raise ValueError(f"unknown rule {rule}")
    order = np.lexsort((np.arange(k), score))   # smallest score first, ties by position
    keep[order[:n]] = False
    return keep
