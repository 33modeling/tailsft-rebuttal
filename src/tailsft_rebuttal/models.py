"""모델 경로: /group-volume/models/<이름> 이 있으면 그것, 없으면 미러 순서대로 받는다 (패턴 출처: sft-diffusion-rl run.sh
SDRL_LOCAL_MODELS·hf-mirror.com 폴백). 막는 사고: e67c578(클러스터에 있는 모델을 다시 받으려 함), 5eb46ed·c7b7cd5(다운로드 대기),
mem:feedback-no-local-model-smoke(이 PC 에서 모델 받기 금지). POLICY R7.
huggingface_hub 는 실제로 받을 때만 import 한다(시험은 이 경로를 부르지 않는다)."""
from __future__ import annotations

import json
import os
from pathlib import Path

PREFIX = "TAILSFT_REBUTTAL"


def local_dir(name):
    """/group-volume/models 에서 이름을 대소문자 무시로 찾는다(이름·대소문자가 달라 같은 모델을 또 받은 사고)."""
    root = Path(os.environ.get(f"{PREFIX}_LOCAL_MODELS", "/group-volume/models"))
    wanted = {name.lower(), name.split("/")[-1].lower(), name.replace("/", "--").lower()}
    try:
        entries = list(root.iterdir())
    except OSError:
        return None
    for cand in entries:
        if cand.name.lower() in wanted and (cand / "config.json").is_file():
            return cand
    return None


def missing_weights(folder):
    """모델 폴더에 없는 가중치 파일 이름들(다 있으면 빈 목록). huggingface_hub 0.36 snapshot_download 는 서버에 닿지 못하면 파일이
    다 있는지 보지 않고 있던 snapshot 폴더를 돌려준다(prep 이 json·txt 만 받아 둔 폴더도)."""
    folder = Path(folder)
    for single in ("model.safetensors", "pytorch_model.bin"):
        if (folder / single).is_file():
            return []
        index = folder / f"{single}.index.json"
        if index.is_file():
            names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
            return [n for n in names if not (folder / n).is_file()]
    return ["model.safetensors"]


def resolve(name, revision=None, download=None, allow_patterns=None):
    """모델 폴더 경로. 공유 폴더에 없을 때만 download(name, revision, endpoint) 를 미러 순서대로 부른다."""
    found = local_dir(name)
    if found:
        return found
    download = download or _snapshot
    errors = []
    for endpoint in os.environ.get(f"{PREFIX}_HF_ENDPOINTS", "https://hf-mirror.com https://huggingface.co").split():
        try:
            path = Path(download(name, revision, endpoint, allow_patterns) if allow_patterns else download(name, revision, endpoint))
            missing = [] if allow_patterns else missing_weights(path)
            if not missing:
                return path
            errors.append(f"{endpoint}: {path} lacks {', '.join(missing[:3])} ({len(missing)} weight files)")
        except Exception as e:  # 다음 미러로
            errors.append(f"{endpoint}: {e}")
    raise RuntimeError(f"cannot get {name}: " + "; ".join(errors))


def _snapshot(name, revision, endpoint, allow_patterns=None):
    from huggingface_hub import snapshot_download
    return snapshot_download(name, revision=revision, endpoint=endpoint, allow_patterns=allow_patterns)
