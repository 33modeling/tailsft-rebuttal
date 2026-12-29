#!/usr/bin/env bash
# tailsft-rebuttal on 스페이스(H100) nodes. Same commands on every node and for every new experiment (no "run.sh v4"):
#   bash scripts/run.sh                  setup once (shared lock), node check, then one worker for all GPUs of this node until
#                                        the queue is done, then the report. Ctrl-C releases this node's tasks; any node
#                                        or a restart resumes them from their last save. When this node already has a
#                                        worker (after an SSH drop), nothing new is started: the screen follows that one.
#                                        A start also tries STOPPED tasks again (at most 2 times per code version).
#   bash scripts/run.sh status [--full]  needs attention, tasks with moving numbers and starts, summary box last (KST)
#   bash scripts/run.sh report           one text file; prints its path
# No CPU tests and no model downloads in this script: tests run on the PC before push (python -m unittest).
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
. "$REPO/scripts/cluster_env.sh"
ACTION=${1:-all}
log() { echo "$(date +%H:%M:%S) [$HOST] $*"; }
py() { "$PY" -m tailsft_rebuttal --work "$WORK" "$@"; }
need_setup() { [ -x "$PY" ] || { echo "setup has not run yet (no $PY): bash scripts/run.sh" >&2; exit 1; }; }

setup() {   # once per code version, under a lock with an owner and heartbeat (stale after 5 min)
  local stamp=$WORK/.setup.done lock=$WORK/.setup.lock beat
  if [ -f "$stamp" ] && [ "$(cut -d' ' -f2 "$stamp")" = "$CODE" ] && [ -x "$PY" ]; then return; fi
  while ! mkdir "$lock" 2>/dev/null; do
    local owner host pid age; owner=$(cat "$lock/owner" 2>/dev/null || true); host=${owner%% *}; pid=${owner##* }
    age=$(( $(date +%s) - $(stat -c %Y "$lock/owner" 2>/dev/null || date +%s) ))
    if { [ "$host" = "$HOST" ] && ! kill -0 "$pid" 2>/dev/null; } || [ "$age" -gt 300 ]; then rm -rf "$lock"; continue; fi
    log "setup is running on ${host:-?}; waiting"; sleep 15
  done
  echo "$HOST $$" > "$lock/owner"
  ( while [ -d "$lock" ]; do touch "$lock/owner" 2>/dev/null || true; sleep 30; done ) & beat=$!
  trap 'kill '"$beat"' 2>/dev/null || true; rm -rf "'"$lock"'"' EXIT
  if [ ! -x "$PY" ]; then /usr/bin/env python3 -m venv "$WORK/.venv"; fi   # venv 만들 때만 기본 python
  # torch·torchvision·torchaudio 는 requirements-h100.txt 에서 한 index 로 같이 설치한다(섞인 CUDA 빌드 사고)
  "$PY" -m pip install -q --timeout 60 --retries 5 -r requirements-h100.txt
  "$PY" -c "import tailsft_rebuttal" || { echo "setup: cannot import tailsft_rebuttal with $PY" >&2; exit 2; }
  "$PY" -m pip freeze > "$WORK/logs/pip-freeze-$CODE.txt"   # exact versions next to the results
  echo "$(date -Iseconds) $CODE $HOST" > "$stamp"
  kill "$beat" 2>/dev/null || true; rm -rf "$lock"; trap - EXIT
}

gpus() {
  command -v nvidia-smi >/dev/null || { echo "no nvidia-smi on $HOST: run this on a GPU node" >&2; exit 2; }
  nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' '
}

# Worker output goes only to its log file; the screen follows it (tail --pid), so an SSH drop does not kill a worker.
# A worker takes a task lease before it touches its GPU; no GPU keep-alive jobs next to training.
PIDS=()
TAIL=
alive() { kill -0 "$1" 2>/dev/null && ! grep -q '^State:[[:space:]]*Z' "/proc/$1/status" 2>/dev/null; }
end_tail() { sleep 1; [ -z "$TAIL" ] || kill "$TAIL" 2>/dev/null || true; TAIL=; }
stop_workers() {
  trap - INT TERM
  log "stopping workers on this node (tasks are released and resume from their last save)"
  for pid in "${PIDS[@]:-}"; do [ -n "$pid" ] && kill -TERM "$pid" 2>/dev/null || true; done
  for pid in "${PIDS[@]:-}"; do while [ -n "$pid" ] && alive "$pid"; do sleep 1; done; done   # also a worker of an earlier run.sh
  end_tail; exit 130
}
node_worker() { [ -x "$PY" ] && "$PY" -m tailsft_rebuttal --work "$WORK" node-worker; }   # "<pid> <log>" of this node's worker
follow_worker() {   # pid, log: a worker started by an earlier run.sh (its SSH session is gone, the worker is not)
  [ "$1" -gt 1 ] || { echo "another worker is starting on $HOST; run this again" >&2; exit 1; }
  log "a worker already runs on this node (pid $1); no second one is started. Following $2 (Ctrl-C stops that worker)"
  PIDS=("$1")
  trap stop_workers INT TERM
  ( trap '' INT; exec tail -n 20 -F "$2" 2>/dev/null ) & TAIL=$!
  while alive "$1"; do sleep 2 || true; done
  end_tail; trap - INT TERM
}
run_workers() {   # one worker per node: every task uses all GPUs of the node (torchrun, one vLLM per GPU, verl)
  local logf start rc=0 other
  gpus >/dev/null
  logf=$WORK/logs/queue-$HOST.log; start=$(stat -c %s "$logf" 2>/dev/null || echo 0)
  trap stop_workers INT TERM
  ( export TAILSFT_REBUTTAL_WORKER_LOG=$logf; exec setsid nice -n 5 "$PY" -m tailsft_rebuttal --work "$WORK" worker --wait ) >>"$logf" 2>&1 &
  PIDS+=($!)
  ( trap '' INT; exec tail -c +$((start + 1)) -F --pid="$!" "$logf" 2>/dev/null ) & TAIL=$!
  log "worker started (all GPUs: $(gpus)); log: $logf; task logs: $WORK/runs/<task>/logs/"
  for pid in "${PIDS[@]}"; do wait "$pid" || rc=$?; done
  end_tail; trap - INT TERM
  if [ "$rc" = 3 ] && other=$(node_worker); then follow_worker $other; rc=0; fi   # two run.sh started at the same moment
  return $rc
}

report() { local out; out=$WORK/logs/report-$HOST-$(date +%Y%m%d-%H%M%S).txt; py report --out "$out" >/dev/null || return $?; echo "$out"; }

case "$ACTION" in
  status) need_setup; py status "${@:2}" ;;
  report) need_setup; report ;;
  all)
    [ $# -le 1 ] || { echo "usage: bash scripts/run.sh [status [--full] | report]" >&2; exit 2; }
    gpus >/dev/null
    worker_rc=0 status_rc=0 report_rc=0
    if running=$(node_worker); then   # before setup: pip must not change the venv under a running worker
      follow_worker $running
    else
      setup
      "$PY" -m tailsft_rebuttal.node_check   # tools, driver vs torch CUDA, socket path length, thread limits, heavy imports
      py restart-failed
      run_workers || worker_rc=$?
    fi
    # A followed worker is not our child. Check the shared queue in both paths.
    py status --require-complete || status_rc=$?
    if out=$(report); then log "report: $out"; else report_rc=$?; log "report failed (exit $report_rc)"; fi
    if [ "$worker_rc" -ne 0 ]; then log "worker exited $worker_rc"; exit "$worker_rc"; fi
    if [ "$status_rc" -ne 0 ]; then exit "$status_rc"; fi
    exit "$report_rc" ;;
  *) sed -n '2,9p' "$0"; exit 2 ;;
esac
