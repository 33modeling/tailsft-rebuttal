"""노드 시작 점검 (run.sh 가 worker 전에 돌림, 모델을 받지 않음). 실패면 종료 코드 2.

막는 사고(supplement): 노드 이미지에 unzip·rsync·ss·curl·nvcc·git-lfs·gh 가 없음 → 파이썬 대체 경로를 알림;
노드마다 드라이버 CUDA 가 다름(12.2 대 13) → torch CUDA 가 드라이버보다 높으면 멈춤; torch·torchvision·torchaudio CUDA 빌드가 섞임 → 멈춤;
vLLM·DataLoader AF_UNIX 소켓 경로 108바이트 초과 → 소켓 폴더와 TMPDIR 길이 확인; 64~256코어 노드 스레드 폭주 → 스레드 상한 확인·적용;
bitsandbytes 등 늦게 불리는 라이브러리가 첫 optimizer step 에서 죽음 → configs/experiment.json "heavy_imports" 를 지금 import."""
from __future__ import annotations

import importlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from . import gpu_check

PREFIX = "TAILSFT_REBUTTAL"
TOOLS = {"unzip": "python zipfile", "rsync": "shutil.copytree / tar", "ss": "/proc/net/tcp", "curl": "urllib.request",
         "nvcc": "(빌드가 필요 없으면 무시)", "git-lfs": "huggingface_hub 로 받기", "gh": "(클러스터에서 쓰지 않음)"}
SOCKET_MAX = 107          # AF_UNIX sun_path 108바이트 - NUL
SOCKET_NAME_ROOM = 48     # vLLM·ZMQ 가 폴더 뒤에 붙이는 이름 길이 여유
TMPDIR_NAME_ROOM = 32     # python multiprocessing 이 TMPDIR 뒤에 붙이는 "/pymp-xxxxxxxx/listener-xxxxxxxx"


def driver_cuda(smi_text):
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", smi_text or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def build_cuda(version):
    """'2.7.1+cu126' → (12, 6); CPU·알 수 없음 → None."""
    m = re.search(r"\+cu(\d+)(\d)$", version or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def check_cuda(driver, torch_cuda, builds):
    problems = []
    if driver and torch_cuda and torch_cuda[0] > driver[0]:
        problems.append(f"torch CUDA {torch_cuda[0]}.{torch_cuda[1]} > driver CUDA {driver[0]}.{driver[1]} on this node: install the cu{driver[0]}x build")
    tags = {k: v for k, v in builds.items() if v}
    if len(set(tags.values())) > 1:
        problems.append("mixed CUDA builds: " + ", ".join(f"{k} cu{v[0]}{v[1]}" for k, v in tags.items()) + " — install torch, torchvision, torchaudio from one index")
    return problems


def check_socket_dir(path, room=SOCKET_NAME_ROOM, name="socket dir"):
    size = len(os.fsencode(str(path)))
    return [] if size + room <= SOCKET_MAX else [f"{name} {path} is {size} bytes; AF_UNIX paths must stay under 108 bytes"]


def check_threads(env):
    return [f"{k} not set (64~256-core nodes oversubscribe)" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS") if not env.get(k)]


def smi_text(seconds=30):
    """nvidia-smi 의 화면. 고장 난 GPU 때문에 끝나지 않는 nvidia-smi 는 죽여도 남을 수 있어 정한 시간만 기다린다."""
    try:
        p = subprocess.Popen(["nvidia-smi"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                             text=True, start_new_session=True)
    except OSError:
        return ""
    try:
        return p.communicate(timeout=seconds)[0]
    except subprocess.TimeoutExpired:
        gpu_check._kill(p)
        p.stdout.close()
        return ""


def run(config=None, env=None, smi=None):
    env = dict(os.environ if env is None else env)
    problems, notes = [], []
    for tool, alt in TOOLS.items():
        if not shutil.which(tool):
            notes.append(f"no {tool} on this node → use {alt}")
    if smi is None:
        smi = smi_text()
    driver = driver_cuda(smi)
    builds, torch_cuda = {}, None
    for mod in ("torch", "torchvision", "torchaudio"):
        try:
            m = importlib.import_module(mod)
            builds[mod] = build_cuda(getattr(m, "__version__", ""))
            if mod == "torch":
                tc = getattr(getattr(m, "version", None), "cuda", None)
                torch_cuda = tuple(int(x) for x in tc.split(".")[:2]) if tc else None
                m.set_num_threads(int(env.get(f"{PREFIX}_TORCH_THREADS", "4")))
        except ImportError:
            pass
    problems += check_cuda(driver, torch_cuda, builds)
    problems += check_socket_dir(env.get(f"{PREFIX}_SOCK_DIR", "/tmp"))
    problems += check_socket_dir(env.get("TMPDIR") or "/tmp", TMPDIR_NAME_ROOM, "TMPDIR")   # DataLoader worker 가 여기에 소켓을 연다
    problems += check_threads(env)
    cfg = json.loads(Path(config).read_text()) if config and Path(config).is_file() else {}
    for mod in cfg.get("heavy_imports", []):
        try:
            importlib.import_module(mod)
        except Exception as e:  # 늦게 불리는 라이브러리는 지금 실패시킨다
            problems.append(f"heavy import {mod} failed now (would fail later at first use): {e}")
    return problems, notes, driver


def main():
    cfg = Path(__file__).resolve().parents[2] / "configs" / "experiment.json"
    problems, notes, driver = run(cfg)
    print(f"node check: driver CUDA {driver and '.'.join(map(str, driver))}, python {sys.executable}")
    for n in notes:
        print("  note:", n)
    for p in problems:
        print("  PROBLEM:", p)
    return 2 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
