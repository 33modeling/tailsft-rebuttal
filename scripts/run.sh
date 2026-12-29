#!/usr/bin/env bash
# tailsft-rebuttal on 스페이스(H100) nodes. Same commands on every node and for every new experiment (no "run.sh v4"):
#   bash scripts/run.sh                  setup once (shared lock), node check, then one worker for all GPUs of this node until
#                                        the queue is done, then the report. Ctrl-C releases this node's tasks; any node
#                                        or a restart resumes them from their last save. When this node already has a
#                                        worker (after an SSH drop), nothing new is started: the screen follows that one.
#                                        A start also tries STOPPED tasks again (at most 2 times per code version).
#                                        Every GPU is tested first; a node with a broken GPU takes no task (exit code 5).
#   bash scripts/run.sh status [--full]  needs attention, tasks with moving numbers and starts, summary box last (KST)
#   bash scripts/run.sh report           one text file; prints its path
# No CPU tests and no model downloads in this script: tests run on the PC before push (python -m unittest).
[ -n "${BASH_VERSION:-}" ] || exec bash "$0" "$@"   # "sh scripts/run.sh" works too
set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
ACTION=${1:-all}
. "$REPO/scripts/cluster_env.sh"
log() { echo "$(date +%H:%M:%S) [$HOST] $*"; }
py() { "$PY" -m tailsft_rebuttal --work "$WORK" "$@"; }
need_setup() { [ -x "$PY" ] || { echo "setup has not run yet (no $PY): bash scripts/run.sh" >&2; exit 1; }; }

# The bootstrap lock must also work before the venv has been created.
SETUP_LOCK=(/usr/bin/env python3 "$REPO/scripts/setup_lock.py" "$WORK" "$HOST" "$$")
setup_current() {
  [ -x "$PY" ] && [ -f "$WORK/.setup.done" ] && [ "$(cut -d' ' -f2 "$WORK/.setup.done")" = "$CODE" ]
}
setup_cleanup() {
  if [ -n "$SETUP_BEAT" ]; then
    kill "$SETUP_BEAT" 2>/dev/null || true
    wait "$SETUP_BEAT" 2>/dev/null || true
  fi
  "${SETUP_LOCK[@]}" release "$SETUP_TOKEN"
}
setup() {
  if setup_current; then return; fi
  SETUP_TOKEN=$("${SETUP_LOCK[@]}" take)
  SETUP_BEAT=
  trap setup_cleanup EXIT
  "${SETUP_LOCK[@]}" beat "$SETUP_TOKEN" & SETUP_BEAT=$!
  if ! setup_current; then
    if [ ! -x "$PY" ]; then TMPDIR=$RT/tmp /usr/bin/env python3 -m venv "$WORK/.venv"; fi
    "${SETUP_LOCK[@]}" check "$SETUP_TOKEN"
    TMPDIR=$RT/tmp "$PY" -m pip install -q --timeout 60 --retries 5 -r requirements-h100.txt
    "${SETUP_LOCK[@]}" check "$SETUP_TOKEN"
    "$PY" -c "import tailsft_rebuttal" || { echo "setup: cannot import tailsft_rebuttal with $PY" >&2; exit 2; }
    "$PY" -m pip freeze > "$WORK/logs/pip-freeze-$CODE.txt"
    "${SETUP_LOCK[@]}" publish "$SETUP_TOKEN" "$CODE"
  fi
  trap - EXIT
  setup_cleanup
}

GPU_BROKEN=5   # exit code when this node takes no task because of its GPUs; the same number when a worker ends for that reason
gpus() {   # ids of all GPUs of the node, also of one that nvidia-smi no longer lists; a hanging nvidia-smi gets 60 s
  local ids f n=0
  if [ -n "${CUDA_VISIBLE_DEVICES+set}" ]; then
    ids=${CUDA_VISIBLE_DEVICES//,/ }
  else
    ids=$(/usr/bin/env python3 "$REPO/src/tailsft_rebuttal/gpu_check.py" --list) || true
    # A GPU that fell off the bus keeps its device file. Files this container may not open (test -r/-w) are other people's.
    for f in "$GPU_DEV"/nvidia[0-9]*; do if [ -r "$f" ] && [ -w "$f" ]; then n=$((n + 1)); fi; done
    set -- $ids
    if [ "$n" -lt $# ]; then n=$#; fi
    ids=$(seq -s ' ' 0 $((n - 1)))
  fi
  if [ -z "${ids// /}" ] || [ "$ids" = -1 ]; then echo "no GPU found on $HOST: run this on a GPU node" >&2; exit 2; fi
  echo "$ids"
}
node_ok() {   # <ids>: every GPU computes and is free, and all of them work together (NCCL). Every task uses all of them, so
  local out='' rc=0 pid fd   # one broken GPU or link rules out the node
  exec {fd}< <(exec "$PY" -m tailsft_rebuttal.gpu_check --idle --group --ids "$*"); pid=$!
  # In the background, so that a signal for run.sh alone also ends the check now (its test processes end with it).
  trap 'trap "" INT TERM HUP; kill -TERM "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; exit 130' INT TERM HUP
  wait "$pid" || rc=$?
  trap - INT TERM HUP
  read -r out <&"$fd" || true
  exec {fd}<&-
  case "$rc:$out" in
    0:?*) ;;
    3:?*|4:) return 1 ;;
    130:*) exit 130 ;;
    *) log "the GPU check itself failed (exit $rc); it says nothing about the GPUs, going on" ;;
  esac
}

# The worker and every child it starts later run a copy of the code of this start: a git pull in the shared checkout must not
# give an old worker new files, nor label a result of new code with the old commit.
RUN_CODE=$REPO
pin_code() {
  local id new=$WORK/code/.new-$HOST-$$-$RANDOM
  if mkdir -p "$new" && cp -R src configs scripts "$new/" && find "$new" -name __pycache__ -type d -prune -exec rm -rf {} + &&
     id=$(cd "$new" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 cksum | cksum | cut -d' ' -f1); then
    RUN_CODE=$WORK/code/$CODE-$id
    [ -d "$RUN_CODE" ] || mv -T "$new" "$RUN_CODE" 2>/dev/null || true   # or another node made the same copy just now
  fi
  rm -rf "$new"
  if [ ! -d "$RUN_CODE/src" ]; then log "cannot copy the code to $WORK/code; running from the checkout: do not update it while a worker runs"; RUN_CODE=$REPO; fi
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
  logf=$WORK/logs/queue-$HOST.log; start=$(stat -c %s "$logf" 2>/dev/null || echo 0)
  trap stop_workers INT TERM
  ( export TAILSFT_REBUTTAL_WORKER_LOG=$logf TAILSFT_REBUTTAL_GPUS="${GPUS// /,}" PYTHONPATH=$RUN_CODE/src; exec setsid nice -n 5 "$PY" -m tailsft_rebuttal --work "$WORK" worker --wait ) >>"$logf" 2>&1 &
  PIDS+=($!)
  ( trap '' INT; exec tail -c +$((start + 1)) -F --pid="$!" "$logf" 2>/dev/null ) & TAIL=$!
  log "worker started (all GPUs: $GPUS); log: $logf; task logs: $WORK/runs/<task>/logs/"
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
    GPUS=$(gpus)
    worker_rc=0 status_rc=0 report_rc=0
    if running=$(node_worker); then   # before setup: pip must not change the venv under a running worker
      follow_worker $running
    else
      pin_code
      setup
      timeout -s KILL 120 "$PY" -m tailsft_rebuttal --work "$WORK" end-orphans || true
      log "checking GPU $GPUS"
      if node_ok $GPUS; then
        "$PY" -m tailsft_rebuttal.node_check   # tools, driver vs torch CUDA, socket path length, thread limits, heavy imports
        py restart-failed
        run_workers || worker_rc=$?
      elif running=$(node_worker); then   # another run.sh started one meanwhile: its task is what holds the GPUs
        follow_worker $running
      else
        worker_rc=$GPU_BROKEN
      fi
    fi
    # A followed worker is not our child. Check the shared queue in both paths.
    py status --require-complete || status_rc=$?
    if out=$(report); then log "report: $out"; else report_rc=$?; log "report failed (exit $report_rc)"; fi
    if [ "$worker_rc" = "$GPU_BROKEN" ]; then
      log "NODE BROKEN: $HOST has a GPU problem (see above). Every task needs all its GPUs ($GPUS), so this node takes no task. Use another node: bash scripts/run.sh"
    fi
    if [ "$worker_rc" -ne 0 ]; then log "worker exited $worker_rc"; exit "$worker_rc"; fi
    if [ "$status_rc" -ne 0 ]; then exit "$status_rc"; fi
    exit "$report_rc" ;;
  *) sed -n '2,10p' "$0"; exit 2 ;;
esac
