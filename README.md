# tailsft-rebuttal

Replication of TailSFT (arXiv 2608.25756) on OLMo-3 7B at the paper's math settings, with the controls it lacks:
the same number of examples left out at random, without the base-model reference, fewer examples, matched sampling
temperature, matched learning rate, three training seeds, and GRPO after each. Design: `docs/DESIGN.md`;
preregistered tests: `configs/prereg.json`; queue: `configs/experiment.json` (built by `src/tailsft_rebuttal/study.py`).

Made from the space-cloud-dev template (setup order and rules: space-cloud-dev README, POLICY.md).

<!-- code-structure:begin -->
## Code structure

![tailsft-rebuttal · Code structure](./docs/code-structure.svg)

[Full-size SVG](./docs/code-structure.svg) · [Source tree `207b5086a8`](https://github.com/33modeling/tailsft-rebuttal/tree/207b5086a81d9422cafb5f4d68ec130e3b4e860c)

<details>
<summary>Source paths and references</summary>

- [`src/tailsft_rebuttal/__main__.py`](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/__main__.py)
  - [L11](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/__main__.py#L11) imports → [`src/tailsft_rebuttal/status.py`](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/status.py)
  - [L12](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/__main__.py#L12) imports → [`src/tailsft_rebuttal/tasks.py`](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/tasks.py)
  - [L14](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/__main__.py#L14) imports → [`src/tailsft_rebuttal/lease.py`](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/lease.py)
- [`src/tailsft_rebuttal/tasks.py`](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/tasks.py)
  - [L147](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/tasks.py#L147) imports → [`src/tailsft_rebuttal/children.py`](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/children.py)
  - [L148](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/tasks.py#L148) imports → [`src/tailsft_rebuttal/data.py`](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/data.py)
  - [L149](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/tasks.py#L149) imports → [`src/tailsft_rebuttal/initce.py`](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/initce.py)
- [`src/tailsft_rebuttal/initce.py`](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/initce.py)
  - [L16](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/initce.py#L16) imports → [`src/tailsft_rebuttal/children.py`](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/children.py)
  - [L17](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/initce.py#L17) imports → [`src/tailsft_rebuttal/resume.py`](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/resume.py)
  - [L74](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/initce.py#L74) imports → [`src/tailsft_rebuttal/data.py`](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/data.py)
- [`src/tailsft_rebuttal/tasks.py:223`](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/tasks.py#L223) · [`run`](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/tasks.py#L223)
  - [L225](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/tasks.py#L225) calls → [`run_example`](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/tasks.py#L76)
  - [L229](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/tasks.py#L229) calls → [`task_dir`](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/tasks.py#L32)
  - [L231](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/tasks.py#L231) calls → [`_start_real`](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/tasks.py#L120)

Related tests

- [`tests/test_fixes.py:14`](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/tests/test_fixes.py#L14) → [`src/tailsft_rebuttal/resume.py`](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/resume.py)
- [`tests/test_study.py:25`](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/tests/test_study.py#L25) → [`src/tailsft_rebuttal/resume.py`](https://github.com/33modeling/tailsft-rebuttal/blob/207b5086a81d9422cafb5f4d68ec130e3b4e860c/src/tailsft_rebuttal/resume.py)

[AGENTS.md](./AGENTS.md)

The map shows selected references at this revision. Follow the linked lines for execution order and branches.

</details>
<!-- code-structure:end -->

## Commands (the same on every node)
```bash
bash scripts/run.sh                 # setup once, node check, one worker using all GPUs of this node, report at the end
bash scripts/run.sh status [--full] # moving numbers, starts, summary box last (KST)
bash scripts/run.sh report          # one text file (results, GRPO selection, preregistered tests)
bash scripts/run.sh retry-failed    # after fixing a cause
```
- Code: this checkout. Results, models, caches: `/group-volume/<user>/tailsft-rebuttal` (`.cluster_env.local.sh` changes it).
- Queue order: data, pilot (100 samples of a released OLMo-3 instruct model; stops everything when fewer than 80% carry
  a boxed answer), base-model loss, SFT seed by seed with evaluations, learning-rate runs, GRPO with evaluations.
- `run.sh` again on a node whose worker still runs (for example after an SSH drop) follows that worker's log; it does not
  start a second one, and Ctrl-C stops the worker as usual.
- Stop with Ctrl-C: the running task saves (SFT checkpoint, generated rows, verl checkpoint) and any node resumes it.

## Tests (this PC, CPU, no model download)
```bash
python3 -m unittest discover -s tests
python3 /home/kms/dev/space-cloud-dev/scripts/precheck.py .
```
