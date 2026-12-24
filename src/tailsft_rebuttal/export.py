"""Write a full state dict as a Hugging Face model folder (bf16 safetensors shards + index, config, tokenizer,
OLMo-3 chat template), then EXPORT.json last. vLLM, verl and transformers read the folder."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from . import lease, prompts
from .resume import write_json

COPY = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        "vocab.json", "merges.txt")
SHARD_BYTES = 4 << 30


def write_hf(state_dict, out, source_dir, info, dtype="bfloat16"):
    import torch
    from safetensors.torch import save_file
    out = Path(out)
    tmp = out.with_name(out.name + ".partial")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    dt = getattr(torch, dtype)
    shards, cur, size = [], {}, 0
    for k in sorted(state_dict):
        t = state_dict[k].detach().to("cpu", dt).contiguous().clone()
        n = t.numel() * t.element_size()
        if cur and size + n > SHARD_BYTES:
            shards.append(cur); cur, size = {}, 0
        cur[k] = t; size += n
    if cur:
        shards.append(cur)
    weight_map, total = {}, 0
    for i, part in enumerate(shards):
        name = f"model-{i + 1:05d}-of-{len(shards):05d}.safetensors"
        save_file(part, str(tmp / name), metadata={"format": "pt"})
        for k, t in part.items():
            weight_map[k] = name; total += t.numel() * t.element_size()
    (tmp / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=1))
    for f in COPY:
        if (Path(source_dir) / f).exists():
            shutil.copy(Path(source_dir) / f, tmp / f)
    cfg = json.loads((tmp / "config.json").read_text())
    cfg["torch_dtype"] = dtype
    cfg.pop("dtype", None)
    (tmp / "config.json").write_text(json.dumps(cfg, indent=1))
    (tmp / "chat_template.jinja").write_text(prompts.chat_template())
    tc = tmp / "tokenizer_config.json"
    if tc.exists():
        d = json.loads(tc.read_text())
        d["chat_template"] = prompts.chat_template()
        tc.write_text(json.dumps(d, indent=1))
    lease.check()                    # writing the shards takes minutes
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    write_json(out / "EXPORT.json", info)
    return out
