"""SFT with example filtering, launched by the sft task under torchrun on every GPU of one node:
    python -m torch.distributed.run --standalone --nproc_per_node=G -m tailsft_rebuttal.sft --spec <run>/spec.json

Paper setting (arXiv 2608.25756, Appendix D.1, D.1.2, Table 18): OLMo-3 7B base, full fine-tuning, sequence length
4096, AdamW (0.9, 0.95), eps 1e-8, weight decay 0.1, clip 1.0, 3% linear warmup then constant learning rate, 2 epochs,
effective batch 64 = 8 ranks x microbatch 2 x 4 accumulation steps, selection batch 16 (one forward pass over all
ranks). Loss = summed target-token CE over the optimizer batch / unmasked target tokens of the batch ("as in
OLMo-3"); left-out examples add neither loss nor tokens. With W ranks the microbatch is 16 / W.

Exactness of the normalization: each micro-step backpropagates the *summed* CE of its kept examples; FSDP averages
gradients over ranks; before clipping, gradients are multiplied by W / D, D = kept target tokens of the optimizer
batch (the same number on every rank because per-example CE and token counts are all-gathered for the selection).

Weight decay is not applied to biases and norm weights (HF Trainer convention; the paper does not say).
Data order: epoch e uses permutation default_rng([seed, 11, e]) of the training rows; the last partial optimizer
batch of an epoch is not used. Random draws (rule "random") come from (seed, micro-step). A resumed run therefore sees
the same examples and the same draws.

Saves: a full checkpoint (model + optimizer, torch.distributed.checkpoint) every `ckpt_minutes` and when the task's
STOP file appears (then STOPPED.json and exit 75; torchrun itself then exits 1); exports (bf16 Hugging Face folders) when the step count reaches each
`export_fracs` x total steps (before any checkpoint at or after that step, so a checkpoint implies the export).
Rank 0 appends one line per optimizer step to steps.jsonl: learning rate, number left out, kept-token loss, gradient
norm, and per selection batch the example ids, current CE and margins (for the analysis of what each rule leaves out)."""
from __future__ import annotations

import argparse
import json
import os
import uuid
import sys
import time
from pathlib import Path

import numpy as np

from . import checkpoints, drop, lease, reliability, rng_state
from .children import INTERRUPTED, should_stop
from .export import valid_export, write_hf
from .initce import collate, example_ce
from .resume import EmergencyStop, read_lines, save_seconds, write_json

import datetime as _dt

# rank 0 alone writes a 14 GB export while the other ranks wait at a barrier: the default 10-minute NCCL timeout
# killed such phases before (TAG-f47deeb); POLICY R9 asks for 6 hours
COLLECTIVE_TIMEOUT = _dt.timedelta(hours=6)
TEST_STOP_AT = "TAILSFT_REBUTTAL_TEST_STOP_AT"   # tests only: behave as if STOP appeared after this step
# torchrun reports any nonzero worker exit, 75 included, as its own exit 1: the task reads this file instead
STOPPED = "STOPPED.json"


class Plan:
    """Which examples each micro-step sees; no torch."""

    def __init__(self, n_rows, *, world, selection=16, batch=64, epochs=2, seed=1):
        if selection % world or batch % selection:
            raise ValueError(f"selection batch {selection} must split over {world} ranks and divide batch {batch}")
        self.n, self.world, self.selection, self.batch, self.epochs, self.seed = n_rows, world, selection, batch, epochs, seed
        self.micro = selection // world
        self.accum = batch // selection
        self.steps_per_epoch = n_rows // batch
        self.total = self.steps_per_epoch * epochs
        if self.total < 1:
            raise ValueError("no full optimizer batch")
        self._perm = {}

    def perm(self, epoch):
        if epoch not in self._perm:
            self._perm = {epoch: np.random.default_rng([self.seed, 11, epoch]).permutation(self.n)}
        return self._perm[epoch]

    def selection_rows(self, step, micro):
        e, within = divmod(step, self.steps_per_epoch)
        start = (within * self.accum + micro) * self.selection
        return self.perm(e)[start:start + self.selection]

    def micro_step(self, step, micro):
        return step * self.accum + micro


def lr_at(step, total, peak, warmup_frac):
    w = max(1, int(round(warmup_frac * total)))
    return peak * min(1.0, (step + 1) / w)


def export_steps(total, fracs):
    return {int(round(f * total)): f for f in fracs}


def _dist():
    import torch
    import torch.distributed as dist
    if "RANK" in os.environ and not dist.is_initialized():
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
            dist.init_process_group("nccl", device_id=torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0))), timeout=COLLECTIVE_TIMEOUT)
        else:
            dist.init_process_group("gloo", timeout=COLLECTIVE_TIMEOUT)
    if dist.is_initialized():
        return dist.get_rank(), dist.get_world_size()
    return 0, 1


def build(spec, world, device):
    import torch
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(spec["model"], torch_dtype=torch.float32, attn_implementation="sdpa",
                                                 local_files_only=True)
    model.config.use_cache = False
    if device.type == "cuda":
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        mesh = init_device_mesh("cuda", (world,))
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        for layer in model.model.layers:
            fully_shard(layer, mesh=mesh, mp_policy=mp)
        fully_shard(model, mesh=mesh, mp_policy=mp)
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "norm" in name or name.endswith(".bias") else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": spec["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=spec["lr"], betas=tuple(spec["betas"]), eps=spec["eps"])
    return model, opt


def save_ckpt(run_dir, step, model, opt, rank, spec=None):
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict
    lease.check()
    began = time.monotonic()
    state = rng_state.capture()
    world = dist.get_world_size() if dist.is_initialized() else 1
    msd, osd = get_state_dict(model, opt)
    generation = [uuid.uuid4().hex if rank == 0 else None]
    if dist.is_initialized():
        dist.broadcast_object_list(generation)
    d = Path(run_dir) / "ckpt" / f"step_{step:07d}_{generation[0]}"
    dcp.save({"model": msd, "optim": osd}, checkpoint_id=str(d))
    rng_state.save(d, state, rank, world)
    if dist.is_initialized():
        dist.barrier()
    if rank == 0:
        lease.check()              # the save may have waited on the shared folder: never touch a new owner's checkpoints
        record = checkpoints.sft_record(d.parent, d.name, step, spec or {})
        if sum(k.startswith("rng-") for k in record["files"]) != world:
            raise RuntimeError("SFT checkpoint missing RNG state")
        checkpoints.publish_sft(d.parent, record)
        reliability.log_cost(Path(run_dir), d, time.monotonic() - began)
    if dist.is_initialized():
        dist.barrier()
    rng_state.restore(state)


def load_ckpt(run_dir, model, opt, spec=None):
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
    # Rank zero verifies file hashes once. Other ranks must see the same choice.
    latest = [None]
    if not dist.is_initialized() or dist.get_rank() == 0:
        latest[0] = checkpoints.choose_sft(Path(run_dir) / "ckpt", spec or {})
    if dist.is_initialized():
        dist.broadcast_object_list(latest)
    latest = latest[0]
    if not latest:
        return 0
    msd, osd = get_state_dict(model, opt)
    state = {"model": msd, "optim": osd}
    dcp.load(state, checkpoint_id=str(Path(run_dir) / "ckpt" / latest["dir"]))
    set_state_dict(model, opt, model_state_dict=state["model"], optim_state_dict=state["optim"])
    rng_state.load(Path(run_dir) / "ckpt" / latest["dir"], latest,
                   dist.get_rank() if dist.is_initialized() else 0,
                   dist.get_world_size() if dist.is_initialized() else 1)
    return int(latest["step"])


def export(spec, model, step, frac, rank):
    import torch.distributed as dist
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
    name = f"sft-{spec['name']}-" + ("final" if frac == 1.0 else f"f{frac}")
    out = Path(spec["export_dir"]) / name
    if valid_export(out):
        return
    sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if rank == 0:
        lease.check()
        write_hf(sd, out, spec["model"], {"run": spec["name"], "step": step, "fraction": frac, "spec": spec, "at": time.time()})
    del sd
    if dist.is_initialized():
        dist.barrier()


def train(spec, run_dir, emergency=None):
    import torch
    import torch.distributed as dist
    rank, world = _dist()
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    from .data import Examples
    ex = Examples(spec["data"])
    if spec["rule"] == "tail" and ex.init_ce is None:
        raise RuntimeError("rule tail needs train_init_ce.npy")
    init = ex.init_ce if ex.init_ce is not None else np.zeros(len(ex), dtype=np.float32)
    plan = Plan(len(ex), world=world, selection=spec["selection_batch"], batch=spec["batch"], epochs=spec["epochs"], seed=spec["seed"])
    exports = export_steps(plan.total, spec["export_fracs"])
    model, opt = build(spec, world, device)
    start = load_ckpt(run_dir, model, opt, spec)
    log = Path(run_dir) / "steps.jsonl"
    if rank == 0:
        lease.check()
        kept = read_lines(log)[:start]
        tmp = log.with_name(log.name + ".tmp")
        tmp.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in kept))
        os.replace(tmp, log)
        write_json(Path(run_dir) / "plan.json", {"total_steps": plan.total, "steps_per_epoch": plan.steps_per_epoch,
                                                   "micro": plan.micro, "accum": plan.accum, "world": world, "inputs": checkpoints.inputs(spec),
                                                   "exports": {str(k): v for k, v in exports.items()}, "start": start})
    pad = spec.get("pad_id", 0)
    test_stop = int(os.environ.get(TEST_STOP_AT, "-1"))
    last_save, last_step = time.monotonic(), start
    interval = save_seconds(default=60 * spec["ckpt_minutes"])
    params = [p for p in model.parameters() if p.requires_grad]

    def gather(t):
        if not dist.is_initialized() or world == 1:
            return t
        out = [torch.empty_like(t) for _ in range(world)]
        dist.all_gather(out, t)
        return torch.cat(out)

    for step in range(start, plan.total):
        lr = lr_at(step, plan.total, spec["lr"], spec["warmup"])
        for g in opt.param_groups:
            g["lr"] = lr
        n = drop.n_drop(step, plan.total, spec["f"], spec["schedule"], plan.selection)
        kept_tokens, kept_ce, all_tokens, all_ce, sel_log = 0, 0.0, 0, 0.0, []
        for micro in range(plan.accum):
            rows = plan.selection_rows(step, micro)
            mine = rows[rank * plan.micro:(rank + 1) * plan.micro]
            inp, lab, att = collate([ex.get(int(i)) for i in mine], pad, max_len=spec["seq_len"])
            out = model(input_ids=inp.to(device), attention_mask=att.to(device))
            s, c = example_ce(out.logits, lab.to(device))
            gs, gc = gather(s.detach().float()), gather(c.detach().float())
            cur = (gs / gc.clamp(min=1)).cpu().numpy()
            if not np.isfinite(cur).all() or not (gc > 0).all().item():
                raise RuntimeError(f"invalid example loss or empty target at step {step + 1}")
            keep = drop.keep_mask(spec["rule"], cur, init[rows], n, seed=spec["seed"], micro_step=plan.micro_step(step, micro))
            mk = torch.tensor(keep[rank * plan.micro:(rank + 1) * plan.micro], device=device, dtype=s.dtype)
            (s * mk).sum().backward()
            gcn, gsn = gc.cpu().numpy(), gs.cpu().numpy()
            kept_tokens += float((gcn * keep).sum()); kept_ce += float((gsn * keep).sum())
            all_tokens += float(gcn.sum()); all_ce += float(gsn.sum())
            sel_log.append({"ids": [int(i) for i in rows], "ce": [round(float(x), 4) for x in cur],
                            "margin": [round(float(x), 4) for x in cur - init[rows]], "keep": [int(k) for k in keep]})
        scale = world / max(kept_tokens, 1.0)
        for p in params:
            if p.grad is not None:
                p.grad.mul_(scale)
        gn = torch.nn.utils.clip_grad_norm_(params, spec["clip"])
        if hasattr(gn, "full_tensor"):
            gn = gn.full_tensor()
        if not np.isfinite(float(gn)):
            raise RuntimeError(f"non-finite gradient norm at step {step + 1}")
        opt.step()
        opt.zero_grad(set_to_none=True)
        done = step + 1
        if rank == 0:
            lease.check()          # raising here ends torchrun, so no rank saves over the new owner
            with open(log, "a") as h:
                h.write(json.dumps({"step": step, "lr": lr, "n_drop": n, "loss_kept": kept_ce / max(kept_tokens, 1),
                                    "loss_all": all_ce / max(all_tokens, 1), "kept_tokens": kept_tokens,
                                    "gnorm": float(gn), "at": time.time(), "sel": sel_log}, sort_keys=True) + "\n")
        if done in exports:
            export(spec, model, done, exports[done], rank)
        flags = torch.tensor([float(should_stop(run_dir) or done == test_stop or bool(emergency and emergency.signal)),
                              float(time.monotonic() - last_save >= interval or done - last_step >= 25)], device=device)
        if dist.is_initialized():
            dist.all_reduce(flags, op=dist.ReduceOp.MAX)
        if done < plan.total and (flags[0] > 0 or flags[1] > 0):
            began = time.monotonic()
            save_ckpt(run_dir, done, model, opt, rank, spec)
            last_save, last_step = time.monotonic(), done
            interval = save_seconds(default=60 * spec["ckpt_minutes"], cost=last_save - began)
            if flags[0] > 0:
                if rank == 0:
                    write_json(Path(run_dir) / STOPPED, {"step": done, "at": time.time()})
                return INTERRUPTED
    if rank == 0:
        lease.check()
        write_json(Path(run_dir) / "DONE.json", {"steps": plan.total, "at": time.time()})
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    a = ap.parse_args(argv)
    spec = json.loads(Path(a.spec).read_text())
    with EmergencyStop() as emergency:
        rc = train(spec, Path(a.spec).parent, emergency)
    try:
        import torch.distributed as dist
        if dist.is_initialized():
            dist.destroy_process_group()
    except Exception:
        pass
    return rc


if __name__ == "__main__":
    sys.exit(main())
