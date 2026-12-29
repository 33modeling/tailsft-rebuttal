"""모델 경로: /group-volume/models/<이름> 이 있으면 그것, 없으면 미러 순서대로 받는다 (패턴 출처: sft-diffusion-rl run.sh
SDRL_LOCAL_MODELS·hf-mirror.com 폴백). 막는 사고: e67c578(클러스터에 있는 모델을 다시 받으려 함), 5eb46ed·c7b7cd5(다운로드 대기),
mem:feedback-no-local-model-smoke(이 PC 에서 모델 받기 금지). POLICY R7.
가중치 파일이 하나라도 없거나 비어 있는 폴더는 쓰지 않고 다음 곳으로 간다(복사하다 만 공유 폴더).
huggingface_hub 는 실제로 받을 때만, 따로 띄운 프로세스(fetch)가 import 한다: 죽은 프로세스가 쥔 다운로드 잠금은 끝없이 기다린다."""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import lease, storage
from .resume import Interrupted

PREFIX = "TAILSFT_REBUTTAL"
DOWNLOAD_STALL = 600.0      # 받는 폴더가 이만큼(초) 자라지 않으면 끝내고 다음 미러로
SHARD = re.compile(r"-\d+-of-\d+\.")
_said = set()


def _say_once(text):
    if text not in _said:
        _said.add(text)
        print(text, file=sys.stderr, flush=True)


def local_dir(name):
    """/group-volume/models 에서 이름을 대소문자 무시로 찾는다(이름·대소문자가 달라 같은 모델을 또 받은 사고)."""
    root = Path(os.environ.get(f"{PREFIX}_LOCAL_MODELS", "/group-volume/models"))
    wanted = {name.lower(), name.split("/")[-1].lower(), name.replace("/", "--").lower()}
    try:
        entries = list(root.iterdir())
    except OSError as error:
        storage.reraise(error)
        return None
    for cand in entries:
        if cand.name.lower() in wanted and (cand / "config.json").is_file():
            missing = missing_weights(cand)
            if not missing:
                return cand
            _say_once(f"model {name}: {cand} is incomplete ({len(missing)} weight files missing or empty: {', '.join(missing[:3])}); not used")
    return None


def missing_weights(folder):
    """모델 폴더에 없거나 빈 가중치 파일 이름들(다 있으면 빈 목록). 형식(safetensors·bin) 하나가 온전하면 된다. huggingface_hub 0.36 snapshot_download 는 서버에 닿지 못하면 파일이
    다 있는지 보지 않고 있던 snapshot 폴더를 돌려준다(prep 이 json·txt 만 받아 둔 폴더도)."""
    folder = Path(folder)

    def there(name):
        try:
            return (folder / name).stat().st_size > 0
        except OSError as error:
            storage.reraise(error)
            return False
    if there("model.safetensors") or there("pytorch_model.bin"):
        return []
    lacking = None
    for index in sorted(folder.glob("*.index.json")):
        try:
            names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
            gone = [n for n in names if not there(n)] if names else [index.name]
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            storage.reraise(error)
            gone = [index.name]
        if not gone:
            return []
        if lacking is None or len(gone) < len(lacking):
            lacking = gone
    if lacking is None and any(there(p.name) and not SHARD.search(p.name) for p in folder.glob("*.safetensors")):
        return []                 # 다른 이름의 한 파일짜리 가중치
    return lacking or ["model.safetensors"]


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
        except Interrupted:
            raise
        except Exception as e:  # 다음 미러로
            storage.reraise(e)
            errors.append(f"{endpoint}: {e}")
    raise RuntimeError(f"cannot get {name}: " + "; ".join(errors))


def _snapshot(name, revision, endpoint, allow_patterns=None):
    return fetch("snapshot_download", name, revision=revision, endpoint=endpoint, allow_patterns=allow_patterns)


FETCH = r"""
import ctypes, json, os, sys
try:      # ends with the worker, however that ends
    ctypes.CDLL(None).prctl(1, 9)
except Exception:
    pass
if os.getppid() != int(sys.argv[1]):
    os._exit(1)
import huggingface_hub
path = getattr(huggingface_hub, sys.argv[2])(sys.argv[3], **json.loads(sys.argv[4]))
print("\nFETCHED", path, flush=True)      # a progress bar may have left its line open
"""


def _bytes(folder):
    total = 0
    for top, _, names in os.walk(folder):
        for n in names:
            try:
                total += os.lstat(os.path.join(top, n)).st_size
            except OSError:
                pass
    return total


def fetch(call, repo, *, tick=5.0, **kw):
    """huggingface_hub.<call>(repo, **kw) 를 자식 프로세스에서 부르고 받은 경로를 돌려준다. 받는 폴더가 DOWNLOAD_STALL 초 동안 자라지
    않으면(받다 죽은 프로세스의 잠금, 끊긴 연결) TimeoutError. 다른 노드가 같은 것을 받는 중이면 폴더가 자라므로 기다린다."""
    home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface")
    kind = "datasets--" if kw.get("repo_type") == "dataset" else "models--"
    folder = Path(os.environ.get("HF_HUB_CACHE") or home / "hub") / (kind + repo.replace("/", "--"))
    with tempfile.TemporaryFile() as out:
        p = subprocess.Popen([sys.executable, "-c", FETCH, str(os.getpid()), call, repo, json.dumps(kw)], stdin=subprocess.DEVNULL,
                             stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            size, grew = _bytes(folder), time.monotonic()
            while True:
                try:
                    p.wait(timeout=min(tick, DOWNLOAD_STALL / 4))
                    break
                except subprocess.TimeoutExpired:
                    pass
                lease.check()
                now = _bytes(folder)
                if now != size:
                    size, grew = now, time.monotonic()
                elif time.monotonic() - grew > DOWNLOAD_STALL:
                    raise TimeoutError(f"no new data for {DOWNLOAD_STALL:.0f} s at {size / 2**30:.1f} GB (a download lock held by a "
                                       "dead process, or no connection)")
        finally:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except OSError:
                    pass
                p.wait()
        out.seek(0)
        text = out.read().decode(errors="replace")
    done = [line[len("FETCHED "):] for line in text.splitlines() if line.startswith("FETCHED ")]
    if p.returncode or not done:
        said = text.strip()[-400:]
        full = storage.in_text(said.rsplit("\n", 1)[-1])
        raise OSError(full, said) if full else RuntimeError(f"download ended with exit code {p.returncode}: {said}")
    return done[-1]
