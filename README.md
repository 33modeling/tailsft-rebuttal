# tailsft-rebuttal

Replication of TailSFT (arXiv 2608.25756) on OLMo-3 7B at the paper's math settings, with the controls it lacks:
the same number of examples left out at random, without the base-model reference, fewer examples, matched sampling
temperature, matched learning rate, three training seeds, and GRPO after each. Design: `docs/DESIGN.md`;
preregistered tests: `configs/prereg.json`; queue: `configs/experiment.json` (built by `src/tailsft_rebuttal/study.py`).

Made from the space-cloud-dev template (setup order and rules: space-cloud-dev README, POLICY.md).

<!-- code-structure:begin -->
## Architecture

[**Data flow, change impact, tests and maintenance →**](./docs/code-atlas.md)

![tailsft-rebuttal · Architecture](./docs/code-structure.svg)

[Full-size SVG](./docs/code-structure.svg) · [Source tree `44008c3a10`](https://github.com/33modeling/tailsft-rebuttal/tree/44008c3a10486011ead5322063a0b47e5c99d30f)

<details>
<summary>Source paths and references</summary>

- [`src/tailsft_rebuttal/__main__.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/__main__.py)
  - [L15](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/__main__.py#L15) imports → [`src/tailsft_rebuttal/children.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/children.py)
  - [L16](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/__main__.py#L16) imports → [`src/tailsft_rebuttal/lease.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/lease.py)
  - [L22](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/__main__.py#L22) imports → [`src/tailsft_rebuttal/tasks.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/tasks.py)
- [`src/tailsft_rebuttal/tasks.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/tasks.py)
  - [L16](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/tasks.py#L16) imports → [`src/tailsft_rebuttal/checkpoints.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/checkpoints.py)
  - [L16](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/tasks.py#L16) imports → [`src/tailsft_rebuttal/operations.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/operations.py)
  - [L245](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/tasks.py#L245) imports → [`src/tailsft_rebuttal/data.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/data.py)
- [`src/tailsft_rebuttal/data.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/data.py)
  - [L23](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/data.py#L23) imports → [`src/tailsft_rebuttal/prompts.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/prompts.py)
  - [L25](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/data.py#L25) imports → [`src/tailsft_rebuttal/resume.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/resume.py)
  - [L50](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/data.py#L50) imports → [`src/tailsft_rebuttal/models.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/models.py)
- [`src/tailsft_rebuttal/tasks.py:368`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/tasks.py#L368) · [`run`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/tasks.py#L368)
  - [L370](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/tasks.py#L370) calls → [`run_example`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/tasks.py#L166)
  - [L374](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/tasks.py#L374) calls → [`task_dir`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/tasks.py#L33)
  - [L376](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/tasks.py#L376) calls → [`changed`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/tasks.py#L56)

Related tests

- [`tests/test_study.py:349`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/test_study.py#L349) → [`src/tailsft_rebuttal/data.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/data.py)
- [`tests/test_fixes.py:14`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/test_fixes.py#L14) → [`src/tailsft_rebuttal/resume.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/resume.py)

[AGENTS.md](./AGENTS.md)

The map shows selected references at this revision. Follow the linked lines for execution order and branches.

</details>
<!-- code-structure:end -->

## Commands (the same on every node)
```bash
bash scripts/run.sh                 # setup once, node check, one worker using all GPUs of this node, report at the end
bash scripts/run.sh status [--full] # moving numbers, starts, summary box last (KST)
bash scripts/run.sh report          # one text file (results, GRPO selection, preregistered tests)
```

Done and left experiments at the last push: [PROGRESS.md](PROGRESS.md). On the cluster: `runs/progress/LIVE.md`, rewritten by every `status`.
- Code: this checkout. Results, models, caches: `/group-volume/<user>/tailsft-rebuttal` (`.cluster_env.local.sh` changes it).
- Queue order: data, pilot (100 samples of a released OLMo-3 instruct model; stops everything when fewer than 80% carry
  a boxed answer), base-model loss, SFT seed by seed with evaluations, learning-rate runs, GRPO with evaluations.
- `run.sh` again on a node whose worker still runs (for example after an SSH drop) follows that worker's log; it does not
  start a second one, and Ctrl-C stops the worker as usual.
- A task that failed twice is STOPPED. The next `run.sh` start tries it again: always after a code change, at most 2 times
  under the same code. A task stopped by a gate waits for new code.
- A GPU task that prints and saves nothing for 2 hours is ended and counted as failed; another live node takes it next.
- `run.sh` tests every GPU (calculation, memory, all GPUs together over NCCL) before it takes a task. Every task needs all
  GPUs of the node, so a node with a broken GPU or link takes none and `run.sh` ends with `NODE BROKEN` and exit code 5.
- After a failed or hung task the worker tests the GPUs again. When the node is at fault, the failure is kept in
  `runs/.failures/` as `node_fault` but not counted against the task (until three different nodes report one), and the
  worker ends; another node resumes the task from its last save.
- Stop with Ctrl-C: the running task saves (SFT checkpoint, generated rows, verl checkpoint) and any node resumes it.

## Tests (this PC, CPU, no model download)
```bash
python3 -m unittest discover -s tests
python3 /home/kms/dev/space-cloud-dev/scripts/precheck.py .
```
