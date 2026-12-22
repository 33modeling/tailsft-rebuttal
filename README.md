# tailsft-rebuttal

Replication of TailSFT (arXiv 2608.25756) on OLMo-3 7B at the paper's math settings, with the controls it lacks:
the same number of examples left out at random, without the base-model reference, fewer examples, matched sampling
temperature, matched learning rate, three training seeds, and GRPO after each. Design: `docs/DESIGN.md`;
preregistered tests: `configs/prereg.json`; queue: `configs/experiment.json` (built by `src/tailsft_rebuttal/study.py`).

Made from the space-cloud-dev template (setup order and rules: space-cloud-dev README, POLICY.md).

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
- Stop with Ctrl-C: the running task saves (SFT checkpoint, generated rows, verl checkpoint) and any node resumes it.

## Tests (this PC, CPU, no model download)
```bash
python3 -m unittest discover -s tests
python3 /home/kms/dev/space-cloud-dev/scripts/precheck.py .
```
