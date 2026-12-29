"""Write a full state dict as a Hugging Face model folder (bf16 safetensors shards + index, config, tokenizer,
OLMo-3 chat template), then EXPORT.json last. vLLM, verl and transformers read the folder."""
from __future__ import annotations

import json
from functools import lru_cache
import shutil
from pathlib import Path

from . import lease, prompts, storage
from .resume import read_json, write_json

COPY = ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        "vocab.json", "merges.txt")
SHARD_BYTES = 4 << 30


@lru_cache(maxsize=256)
def _tensor_keys(path, identity):
    # safe_open checks the offsets against the actual file size without loading the tensors.
    from safetensors import safe_open
    with safe_open(str(path), framework="np") as tensors:
        return frozenset(tensors.keys())


def valid_weights(path):
    """Require a readable config and every tensor referenced by a Hugging Face safetensors index."""
    path = Path(path)
    config = read_json(path / "config.json")
    if not isinstance(config, dict) or not config:
        return False
    index = path / "model.safetensors.index.json"
    parts = {}
    if index.exists():
        data = read_json(index)
        mapping = data.get("weight_map") if isinstance(data, dict) else None
        if not isinstance(mapping, dict) or not mapping:
            return False
        for key, name in mapping.items():
            if not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors"):
                return False
            parts.setdefault(name, set()).add(key)
    else:
        parts["model.safetensors"] = None
    from safetensors import SafetensorError
    for name, wanted in parts.items():
        part = path / name
        try:
            st = part.stat()
            if not part.is_file() or not st.st_size:
                return False
            keys = _tensor_keys(part, (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
        except (OSError, ValueError, SafetensorError) as error:
            storage.reraise(error)
            return False
        if not keys or (wanted is not None and keys != wanted):
            return False
    return True


def valid_export(path, *, step=None):
    meta = read_json(Path(path) / "EXPORT.json")
    if not isinstance(meta, dict) or not meta:
        return False
    if step is not None:
        source = meta.get("from")
        if not isinstance(source, str) or Path(source).name != f"global_step_{step}":
            return False
    return valid_weights(path)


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
