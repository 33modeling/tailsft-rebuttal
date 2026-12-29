# shellcheck shell=bash
# 스페이스(H100) 클러스터 환경. run.sh 가 source 한다. 패턴 출처: sft-diffusion-rl scripts/run.sh, fdmu cluster_env.sh.
# 막는 사고: 1dc280c·V8-083/088(경로·권한), 5eb46ed·c7b7cd5(HF 대기), 9월 stale export(셸에 남은 옛 변수가 고정 경로를 덮음),
# venv python 을 잃음(심볼릭 링크를 풀어 기본 python 으로 실행), vLLM AF_UNIX 소켓 경로 108바이트 초과, 64~256코어 노드 스레드 폭주.
#  - 경로는 여기서 **무조건** 정한다(`${X:-기본}` 금지). 바꾸려면 checkout 루트의 `.cluster_env.local.sh`(git 에 넣지 않음)에
#    GV, WORK, PY, ALLOW_ANY_WORK, NODE_LOCK, CODE 를 적는다 — 파일로만 바꾼다.
#  - 결과·캐시·venv·로그는 $WORK=/group-volume/<user>/tailsft-rebuttal, HOME·캐시는 $WORK/runtime/<user>/<host>.
#  - 소켓과 TMPDIR 은 짧은 노드 로컬 폴더(/tmp/sp-<uid>-<pid>)에: AF_UNIX 경로는 108바이트 아래여야 하고, torch DataLoader 의
#    worker 는 TMPDIR 아래에 소켓을 만들어 경로가 길면 멈춘다(PIV-04f604c). 큰 임시 파일이 생기는 설치(pip)만 $RT/tmp 를 쓴다.
GV=/group-volume
PROJ_USER=$(id -un)
if [ ! -d "$GV/$PROJ_USER" ]; then   # 로그인 이름 폴더가 없으면 이 uid 가 가진 group-volume 폴더
  own=$(find "$GV" -mindepth 1 -maxdepth 1 -type d -user "$(id -u)" 2>/dev/null | head -1 || true)
  if [ -n "$own" ]; then PROJ_USER=$(basename "$own"); fi
fi
WORK=$GV/$PROJ_USER/tailsft-rebuttal
PY=$WORK/.venv/bin/python          # venv 의 bin/python 을 그대로 부른다(readlink -f·realpath 로 풀지 않는다)
ALLOW_ANY_WORK=0
NODE_LOCK=/tmp/sp-$(id -u)-worker.lock   # 노드에 worker 하나(node_lock.py). 노드 로컬: hostname 이 겹치거나 바뀌어도 맞다
GPU_DEV=/dev                       # 드라이버의 nvidia<N> 장치 파일이 있는 폴더(시험에서만 바꾼다)
CODE=$(git -c safe.directory='*' -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)
if [ -f "$REPO/.cluster_env.local.sh" ]; then . "$REPO/.cluster_env.local.sh"; fi
case "$WORK" in
  "$GV"/*) ;;
  *) [ "$ALLOW_ANY_WORK" = 1 ] || { echo "refusing WORK=$WORK: outputs must live under $GV (set ALLOW_ANY_WORK=1 in .cluster_env.local.sh)" >&2; exit 2; } ;;
esac
HOST=$(hostname -s)
RT=$WORK/runtime/$(id -un)/$HOST
SOCK=/tmp/sp-$(id -u)-$$
if [ "${ACTION:-all}" = status ] && [ -d "$WORK/runs" ] && [ ! -w "$WORK" ]; then RT=$SOCK; fi   # 읽기만 되는 계정도 status 는 본다
if [ "$RT" = "$SOCK" ]; then mkdir -p "$RT/home" "$RT/cache"
else mkdir -p "$WORK/runs" "$WORK/logs" "$WORK/hf" "$RT/home" "$RT/tmp" "$RT/cache" || { echo "cannot create $WORK (group volume missing or not writable)" >&2; exit 2; }; fi
export HOME=$RT/home TMPDIR=$SOCK XDG_CACHE_HOME=$RT/cache PIP_CACHE_DIR=$RT/cache/pip
if [ -d "$GV/data/hf_home" ] && [ -w "$GV/data/hf_home" ]; then export HF_HOME=$GV/data/hf_home; else export HF_HOME=$WORK/hf; fi
export HF_HUB_CACHE=$HF_HOME/hub HF_MODULES_CACHE=$RT/cache/hf_modules HF_ENDPOINT=https://hf-mirror.com
export TAILSFT_REBUTTAL_HF_ENDPOINTS="https://hf-mirror.com https://huggingface.co" TAILSFT_REBUTTAL_LOCAL_MODELS=$GV/models
export TAILSFT_REBUTTAL_SOCK_DIR=$SOCK VLLM_RPC_BASE_PATH=$SOCK
mkdir -p "$TAILSFT_REBUTTAL_SOCK_DIR" && chmod 700 "$TAILSFT_REBUTTAL_SOCK_DIR"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false TAILSFT_REBUTTAL_TORCH_THREADS=4
export HF_HUB_DISABLE_TELEMETRY=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
# vLLM: no FlashInfer (its kernels JIT-compile with nvcc, missing on some nodes: PIV-752e129); Ray sockets in a short
# node-local folder (AF_UNIX 108-byte limit: PIV-04f604c)
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ATTENTION_BACKEND=FLASH_ATTN RAY_TMPDIR=/tmp/sp-$(id -u)-ray
export PYTHONPATH=$REPO/src TAILSFT_REBUTTAL_WORK=$WORK TAILSFT_REBUTTAL_CODE=$CODE TAILSFT_REBUTTAL_NODE_LOCK=$NODE_LOCK
echo "paths: WORK=$WORK PY=$PY HF_HOME=$HF_HOME TMPDIR=$TMPDIR SOCK=$TAILSFT_REBUTTAL_SOCK_DIR CODE=$CODE" >&2
if [ -L "$REPO/runs" ]; then
  [ "$(readlink -f "$REPO/runs")" = "$(readlink -f "$WORK/runs")" ] || ln -sfn "$WORK/runs" "$REPO/runs" || [ "${ACTION:-all}" = status ]
elif [ -e "$REPO/runs" ]; then
  echo "$REPO/runs is a real directory; move it into $WORK/runs and rerun" >&2; exit 2
else
  ln -s "$WORK/runs" "$REPO/runs" || [ -L "$REPO/runs" ] || [ "${ACTION:-all}" = status ]   # another node may have just made it
fi
