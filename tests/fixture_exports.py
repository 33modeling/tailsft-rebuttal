"""Real, one-element safetensors files and fake verl rows for CPU recovery tests."""
import json
from pathlib import Path
import struct

from tailsft_rebuttal import grpo
from tailsft_rebuttal.resume import write_json


def exported_model(out, info=None, *, indexed=False):
    out = Path(out)
    write_json(out / "config.json", {"model_type": "tiny"})
    mapping = {"w": "model.safetensors"} if not indexed else {"w": "shard.safetensors", "v": "shard2.safetensors"}
    if indexed:
        write_json(out / "model.safetensors.index.json", {"weight_map": mapping})
    for key, name in mapping.items():
        header = json.dumps({key: {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode()
        header += b" " * (-len(header) % 8)
        (out / name).write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<f", 0.5))
    write_json(out / "EXPORT.json", info or {"run": out.name})


def merge(step_dir, out, py=None):
    exported_model(out, {"from": str(step_dir)}, indexed=True)


def plan():
    return {"inputs": {grpo._input_id("p"): 4}, "rows": 4, "n": 4, "prompt_len": 512, "before_filter": 1}


def validation(path, step, count=4, prompt="p"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text((json.dumps({"input": prompt, "step": step, "score": 1}) + "\n") * count)
