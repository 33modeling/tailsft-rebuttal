# Agent guide: tailsft-rebuttal

Replication of TailSFT (arXiv 2608.25756) on OLMo-3 7B, math setting, with the controls the paper lacks. Read `README.md`, then `docs/DESIGN.md` (arms, copied settings, deviations) and `configs/prereg.json` (tests). **This repository is public**: no tokens, host names, personal paths or private notes in files, logs or commit messages.

## State
- The repository holds code, design and preregistration. It holds no results. Do not state an outcome, a measured cost or "works on the cluster" without a report file from an actual run, and say which run it came from.
- The FSDP2 path (8 ranks), vLLM generation and the verl run cannot be checked on the development PC. Say so when a change touches them.
- GPU-hour figures in `docs/DESIGN.md` are estimates made before any run.

## Progress record: how many experiments are done and how many are left

User rule (2026-12-28): every push records the state of the experiments, so that an agent can answer "how far are we".

**Answering the human** ("현황", "몇 개 남았어"):
- On a cluster node: run `bash scripts/run.sh status`, then read `runs/progress/LIVE.md` (rewritten by every `status` and `report`:
  done, left, running and failed counts per stage, stopped tasks, difference to 1, 6 and 24 hours earlier).
  `history.jsonl` in the same folder keeps the older counts.
- Without the cluster: read `PROGRESS.md`. Give the time of the report its done counts come from.
- Say, in this order: total, done, left, failed; which stages are running or left; what is stopped and what it needs;
  what changed since the last record; the time of the numbers. Counts are tasks, as in `status`. `?` means not known: never write 0 for it.

**Every push** (the hook `.githooks/pre-push` refuses a push without it):
1. A new cluster report arrived: `python3 scripts/progress.py import <report.txt>` (full file or short copy).
2. `python3 scripts/progress.py update --note "<what this push changes>"`, as the last step before the commit. Commit
   `PROGRESS.md` and `docs/progress/` together with the change. Do not edit these files by hand, except `todo` in
   `docs/progress/cluster.json` (what a human has to do next; an import clears it).
3. In a new clone turn the hook on once: `python3 scripts/progress.py hook`. Never push with `--no-verify`.
4. A new task kind needs one line in `GROUPS` of `scripts/progress_plan.py`. `scripts/progress.py` is the same file in opd-multilingual,
   offpolicy-misranking and tailsft-rebuttal: change all three together. Test: `test_progress.py`.

## Preregistration
- `configs/prereg.json` was registered before any run. Do not change hypotheses, margin, primary metric or test family to fit results. A new idea is a new, separately dated entry, labelled exploratory or registered before its own run.
- Changing arms, seeds, data, sampling or SFT/GRPO settings changes the study. Record it in `docs/DESIGN.md` under "Deviations" with the reason. Never mix rows from two settings in one arm.
- Every test is reported whatever its direction. H3 is descriptive only.

## Where to change what
| Change | File |
|---|---|
| Arms, seeds, grids, SFT and GRPO settings | `configs/experiment.json` (`study`) |
| Task list, order, dependencies, evaluation protocols | `src/tailsft_rebuttal/study.py` (`build`, `BENCHES`) |
| How a task kind runs and when it counts as done | `src/tailsft_rebuttal/tasks.py` |
| Left-out rules (tail, random, current) | `src/tailsft_rebuttal/drop.py` |
| SFT step, checkpoint, resume | `src/tailsft_rebuttal/sft.py`, `resume.py` |
| Base-model loss l_0 | `src/tailsft_rebuttal/initce.py` |
| GRPO through verl, its reward, HF export | `src/tailsft_rebuttal/grpo.py`, `reward.py`, `export.py` |
| Generation and scoring | `src/tailsft_rebuttal/evaluate.py`, `gen.py`, `grader.py`, `passk.py` |
| Report and preregistered tests | `src/tailsft_rebuttal/analysis.py` |
| Queue: worker loop, leases, failures | `src/tailsft_rebuttal/__main__.py`, `lease.py`, `node_lock.py`, `children.py`, `gate.py` |
| Cluster paths, caches, node limits | `scripts/cluster_env.sh`; per machine only in `.cluster_env.local.sh` (not in git) |

The task list is built from `study` at load time; do not write tasks into `configs/experiment.json` by hand. `tests/fixtures/template_experiment.json` is only for the template tests.

## Rules that are easy to break
- The commands stay the same for every experiment: `bash scripts/run.sh`, `status [--full]`, `report`, `retry-failed`. No arguments such as `run.sh v2`. No CPU tests in `run.sh`.
- One worker per node; each task uses all GPUs of that node. `node_lock.py` holds the node; `run.sh` on a node with a live worker follows it and starts nothing.
- Before writing to the shared folder call `lease.check()`: a worker that stalled may have lost its task, and then it must stop without saving.
- Saved answers are reused only under the same `evaluate.setting` (prompt format, sampling, model), saved scores only from the same `grader.version()`. The prompt format may change only until the pilot has passed.
- `rand` and `cur` must leave out the same number of examples per selection batch as `tail`, and one training seed gives the same data order in every arm. Otherwise the arms cannot be compared seed by seed.
- One grader for every arm, for reward and evaluation.
- The pilot (`pilot/eval-format`) gates everything that needs model output. Do not bypass it or lower `pilot_min_boxed` to get past a failure.
- A stop signal or a lost node is not a failure: save, release the lease, resume from the last save. Failures are counted per task and code version. Three different tasks failing in a row end the worker (`NODE STOPPED`), and a failed task goes to another live node first. Do not clear failure records at start.
- Task completion, interruption and GPU checks must work under `torchrun`, where a child's exit code is not the worker's own.
- The cluster writes plain text, JSON and similar data, never `.tex`. `report` accepts only a `.txt` path.
- `--limit` is refused for this config: shortened runs are never results.
- Package versions in `requirements-h100.txt` depend on each other (vLLM, torch CUDA build, verl, transformers). Do not raise one alone.
- Outputs, caches and the venv live under the group volume; `runs` in the checkout is a link. Do not run `git pull` in a checkout with a live worker.

The queue, lease, resume and status code comes from the space-cloud-dev template. Check whether a fix there applies here, and the reverse.

## Tests (CPU, no model downloads)
```bash
python3 -m unittest discover -s tests
```
- The SFT step and resume tests need `torch` and `transformers`; the grader tests need `math_verify`. Without them those tests are skipped, and `TorchrunStopTest` in `tests/test_fixes.py` ends in an error because it starts `torch.distributed.run`. Report skipped tests as not run.
- Before a push also run the space-cloud-dev `scripts/precheck.py` on this checkout (see README); its last line must be `PRECHECK PASS`.
- Do not download models or run them on the development PC.

## Commits
Author 33modeling. Messages start with `[Skip CI] [skip review]`. No Co-Authored-By or generated-by lines, no force push. Do not commit `runs`, models, data or `.cluster_env.local.sh`.
