"""The study: every task, built from configs/experiment.json "study". Order = queue priority (workers take the first
task that can start): data, pilot, base-model CE, then SFT seed by seed with its evaluations, then the learning-rate
runs, then GRPO with its evaluations. docs/DESIGN.md explains each arm; configs/prereg.json the tests."""
from __future__ import annotations

KS = (1, 2, 4, 8, 16, 32)

# Evaluation protocols (arXiv 2608.25756, Appendix D.1.2 "Evaluation protocol"): MATH-500 at T 1.0 / top-p 1.0,
# 16 samples, 8192 generated tokens, context 16384 (Level-5 subset reported; the full set is reported too);
# AIME 2022-2025 at T 0.6 / top-p 0.95, 32 samples, generation and context 8192; OMEGA-500 at T 1.0 / top-p 1.0,
# 16 samples, 4096 generated tokens, context 8192. Three evaluation seed sets each.
BENCHES = {
    "m500": {"file": "m500", "n": 16, "temperature": 1.0, "top_p": 1.0, "max_tokens": 8192, "max_model_len": 16384, "seeds": [0, 1, 2]},
    "aime": {"file": "aime", "n": 32, "temperature": 0.6, "top_p": 0.95, "max_tokens": 8192, "max_model_len": 8192, "seeds": [0, 1, 2]},
    "omega": {"file": "omega", "n": 16, "temperature": 1.0, "top_p": 1.0, "max_tokens": 4096, "max_model_len": 8192, "seeds": [0, 1, 2]},
    # training curves of GRPO runs: MATH-500 Level 5, one seed set
    "l5c": {"file": "m500", "level": 5, "n": 16, "temperature": 1.0, "top_p": 1.0, "max_tokens": 8192, "max_model_len": 16384, "seeds": [0]},
    # pilot: 100 MATH-500 problems, one sample each, from a released OLMo-3 instruct model (checks prompt, stop tokens, parser)
    "pilot": {"file": "m500", "first": 100, "order_seed": 0, "n": 1, "temperature": 0.6, "top_p": 0.95, "max_tokens": 4096,
              "max_model_len": 8192, "seeds": [0]},
}
BENCH_ROWS = {"m500": 500 * 3, "aime": 120 * 3, "omega": 500 * 3, "l5c": 134, "pilot": 100}


def sft_id(arm, lr, seed):
    return f"{arm}-lr{lr:g}-s{seed}"


def build(study):
    s = study
    tasks = [{"id": "prep/data", "kind": "prep", "rows": 1},
             {"id": "pilot/eval-format", "kind": "eval", "model": "pilot", "bench": "pilot", "rows": BENCH_ROWS["pilot"],
              "gate": {"min_ok": s["pilot_min_boxed"]}, "after": ["prep/data"]},
             {"id": "prep/init-ce", "kind": "init_ce", "rows": 1, "after": ["prep/data", "pilot/eval-format"]}]
    base_after = ["prep/data", "pilot/eval-format"]
    for b in ("m500", "aime", "omega"):
        tasks.append({"id": f"eval/base/{b}", "kind": "eval", "model": "base", "bench": b, "rows": BENCH_ROWS[b], "after": base_after})
    sft = s["sft"]

    def sft_task(arm, lr, seed):
        a = s["arms"][arm]
        rid = sft_id(arm, lr, seed)
        fr = [1.0] + ([s["fewer_examples_fraction"]] if arm == s["fewer_examples_arm"] and lr == sft["lr"] else [])
        return {"id": f"sft/{rid}", "kind": "sft", "rows": 1, "after": ["prep/init-ce"], "name": rid,
                "sft": {**sft, "lr": lr, "seed": seed, "rule": a["rule"], "f": a["f"], "schedule": a["schedule"],
                        "export_fracs": sorted(fr)}}

    def evals(rid, benches, after, at=None, temps=None):
        out = []
        key = f"sft:{rid}" + (f"@{at}" if at else "")
        tag = rid + (f"@{at}" if at else "")
        for b in benches:
            for t in (temps or {}).get(b, [None]):
                tid = f"eval/{tag}/{b}" + (f"-T{t:g}" if t is not None else "")
                out.append({"id": tid, "kind": "eval", "model": key, "bench": b, "rows": BENCH_ROWS[b], "after": after,
                            **({"temperature": t} if t is not None else {})})
        return out

    for seed in s["seeds"]:
        for arm in s["main_arms"]:
            tasks.append(sft_task(arm, sft["lr"], seed))
        for arm in s["main_arms"]:
            rid = sft_id(arm, sft["lr"], seed)
            after = [f"sft/{rid}", "pilot/eval-format"]
            tasks += evals(rid, ("m500", "aime", "omega"), after)
            if arm == s["fewer_examples_arm"]:
                tasks += evals(rid, ("m500", "aime"), after, at=s["fewer_examples_fraction"])
                tasks += evals(rid, ("m500", "aime"), after, temps=s["temperature_grid"])
    for arm in s["lr_arms"]:
        for lr in s["lr_grid"]:
            for seed in s["lr_seeds"]:
                tasks.append(sft_task(arm, lr, seed))
                rid = sft_id(arm, lr, seed)
                tasks += evals(rid, ("m500", "aime"), [f"sft/{rid}", "pilot/eval-format"])
    g = s["grpo"]
    for seed in s["seeds"]:
        for arm in s["grpo_arms"]:
            init = sft_id(arm, sft["lr"], seed)
            gid = f"{arm}-s{seed}"
            tasks.append({"id": f"grpo/{gid}", "kind": "grpo", "rows": g["expected_steps"], "init": init, "seed": seed,
                          "grpo": g, "after": [f"sft/{init}", "pilot/eval-format"]})
            for at in ("sel", "last"):
                for b in ("m500", "aime"):
                    tasks.append({"id": f"eval/grpo-{gid}@{at}/{b}", "kind": "eval", "model": f"grpo:{gid}@{at}", "bench": b,
                                  "rows": BENCH_ROWS[b], "after": [f"grpo/{gid}"]})
            tasks.append({"id": f"eval/grpo-{gid}@all/l5c", "kind": "eval", "model": f"grpo:{gid}@all", "bench": "l5c",
                          "rows": BENCH_ROWS["l5c"] * (g["expected_steps"] // g["save_freq"] + 1), "after": [f"grpo/{gid}"]})
    ids = [t["id"] for t in tasks]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate task ids")
    known = set(ids)
    for t in tasks:
        missing = [a for a in t.get("after", []) if a not in known]
        if missing:
            raise ValueError(f"{t['id']} waits for unknown {missing}")
    return tasks
