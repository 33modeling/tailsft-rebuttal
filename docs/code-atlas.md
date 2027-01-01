# tailsft-rebuttal · Code and operations

[README](../README.md) · [SVG](./code-atlas.svg) · [Git `44008c3a10`](https://github.com/33modeling/tailsft-rebuttal/tree/44008c3a10486011ead5322063a0b47e5c99d30f)

Selected 56 of 56 candidate files. Links open that exact revision. This is a static analysis.

![tailsft-rebuttal · Source evidence](./code-atlas.svg)

## 01 · Data flow

Each site is independent. Follow the calls to check whether they share the same data.

- **Input** · `parse_args` [`src/tailsft_rebuttal/__main__.py:45`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/__main__.py#L45) · `read_json` [`src/tailsft_rebuttal/evaluate.py:20`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/evaluate.py#L20)
- **Process** · `parse_args` [`src/tailsft_rebuttal/__main__.py:45`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/__main__.py#L45) · `json.loads` [`src/tailsft_rebuttal/evaluate.py:67`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/evaluate.py#L67)
- **Storage** · `write_text` [`src/tailsft_rebuttal/__main__.py:62`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/__main__.py#L62) · `write_text` [`src/tailsft_rebuttal/sft.py:214`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/sft.py#L214)
- **Output** · `print` [`src/tailsft_rebuttal/__main__.py:49`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/__main__.py#L49) · `print` [`src/tailsft_rebuttal/evaluate.py:201`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/evaluate.py#L201)

## 02 · Call sequence

[`src/tailsft_rebuttal/__main__.py:32`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/__main__.py#L32) · `main` · Call sites

1. [`ArgumentParser:33`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/__main__.py#L33)
2. [`add_argument:34`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/__main__.py#L34)
3. [`add_subparsers:36`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/__main__.py#L36)
4. [`add_parser:37`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/__main__.py#L37)
5. [`parse_args:45`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/__main__.py#L45)
6. [`holder:47`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/__main__.py#L47)

Listed in source order. Branches, nesting and asynchronous calls can change runtime order.

## 03 · Change impact

Inspect direct dependents and reachable tests before editing. Totals include transitive dependents.

- **[`src/tailsft_rebuttal/resume.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/resume.py)** · Dependents 30 · [`src/tailsft_rebuttal/__main__.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/__main__.py), [`src/tailsft_rebuttal/analysis.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/analysis.py), [`src/tailsft_rebuttal/checkpoints.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/checkpoints.py), [`src/tailsft_rebuttal/children.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/children.py) …
  - Tests · [`tests/fixture_exports.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/fixture_exports.py), [`tests/test_broken_node.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/test_broken_node.py), [`tests/test_first_run_bugs.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/test_first_run_bugs.py) …
- **[`src/tailsft_rebuttal/lease.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/lease.py)** · Dependents 25 · [`src/tailsft_rebuttal/__main__.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/__main__.py), [`src/tailsft_rebuttal/checkpoints.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/checkpoints.py), [`src/tailsft_rebuttal/children.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/children.py), [`src/tailsft_rebuttal/evaluate.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/evaluate.py) …
  - Tests · [`tests/test_broken_node.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/test_broken_node.py), [`tests/test_first_run_bugs.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/test_first_run_bugs.py), [`tests/test_gpu_fault.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/test_gpu_fault.py) …
- **[`src/tailsft_rebuttal/__init__.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/__init__.py)** · Dependents 13 · [`scripts/progress_plan.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/scripts/progress_plan.py), [`tests/fixture_exports.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/fixture_exports.py), [`tests/test_broken_node.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/test_broken_node.py), [`tests/test_first_run_bugs.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/test_first_run_bugs.py) …
  - Tests · [`tests/fixture_exports.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/fixture_exports.py), [`tests/test_broken_node.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/test_broken_node.py), [`tests/test_first_run_bugs.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/test_first_run_bugs.py) …
- **[`src/tailsft_rebuttal/children.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/children.py)** · Dependents 13 · [`src/tailsft_rebuttal/__main__.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/__main__.py), [`src/tailsft_rebuttal/evaluate.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/evaluate.py), [`src/tailsft_rebuttal/gen.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/gen.py), [`src/tailsft_rebuttal/grpo.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/grpo.py) …
  - Tests · [`tests/test_study.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/test_study.py)
- **[`src/tailsft_rebuttal/storage.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/storage.py)** · Dependents 26 · [`src/tailsft_rebuttal/__main__.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/__main__.py), [`src/tailsft_rebuttal/children.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/children.py), [`src/tailsft_rebuttal/data.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/data.py), [`src/tailsft_rebuttal/evaluate.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/evaluate.py) …
  - Tests · [`tests/test_broken_node.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/test_broken_node.py), [`tests/test_first_run_bugs.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/test_first_run_bugs.py), [`tests/test_gpu_fault.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/test_gpu_fault.py) …

## 04 · Architecture

The [structure map](./code-structure.svg) locates modules and declarations.

- **Network** · `fetch` [`src/tailsft_rebuttal/data.py:57`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/data.py#L57) · `fetch` [`src/tailsft_rebuttal/models.py:104`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/models.py#L104)

- [`src/tailsft_rebuttal/__main__.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/__main__.py) → imports [`src/tailsft_rebuttal/children.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/children.py) · imports [`src/tailsft_rebuttal/lease.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/lease.py) · imports [`src/tailsft_rebuttal/tasks.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/tasks.py)
- [`src/tailsft_rebuttal/tasks.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/tasks.py) → imports [`src/tailsft_rebuttal/checkpoints.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/checkpoints.py) · imports [`src/tailsft_rebuttal/operations.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/operations.py) · imports [`src/tailsft_rebuttal/data.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/data.py)
- [`src/tailsft_rebuttal/data.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/data.py) → imports [`src/tailsft_rebuttal/prompts.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/prompts.py) · imports [`src/tailsft_rebuttal/resume.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/resume.py) · imports [`src/tailsft_rebuttal/models.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/models.py)
- [`run:368`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/tasks.py#L368) → calls [`run_example:166`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/tasks.py#L166) · calls [`task_dir:33`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/tasks.py#L33) · calls [`changed:56`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/tasks.py#L56)

## 05 · Repository references

No displayable direct references in sampled code, configuration or README.

## 06 · Storage and schema

No CREATE TABLE declarations found in scope. An ORM or external database may still exist.

- **Storage** · `write_text` [`src/tailsft_rebuttal/__main__.py:62`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/__main__.py#L62) · `write_text` [`src/tailsft_rebuttal/sft.py:214`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/sft.py#L214)

## 07 · Build and release

Declaration order by file. Verify deployment status in the remote run history.

- [`requirements-h100.txt`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/requirements-h100.txt) · [`requirements-h100.txt:1`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/requirements-h100.txt#L1)

## 08 · Keeping this map current

The owner’s local updater checks new default branch commits and refreshes diagrams when inputs change. Manual edits to managed sections or a branch change stop automatic publication.

This repository requires a dedicated preflight. The updater prepares a review copy only.

## 09 · Test evidence

16 candidate test files · 5 files directly referenced from tests. Static references do not measure execution or coverage.

Line coverage unknown. No usable coverage-summary.json at the root or in coverage/.

[`tests/fake_gpu/torch/__init__.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/fake_gpu/torch/__init__.py), [`tests/fake_gpu/torch/distributed/__init__.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/fake_gpu/torch/distributed/__init__.py), [`tests/fixture_exports.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/fixture_exports.py), [`tests/test_broken_node.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/test_broken_node.py), [`tests/test_first_run_bugs.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/test_first_run_bugs.py), [`tests/test_fixes.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/test_fixes.py), [`tests/test_gpu_check.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/test_gpu_check.py), [`tests/test_gpu_fault.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/test_gpu_fault.py) …

- [`tests/test_h100.py:15`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/test_h100.py#L15) → [`src/tailsft_rebuttal/__init__.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/__init__.py)
- [`tests/test_fixes.py:13`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/test_fixes.py#L13) → [`src/tailsft_rebuttal/__init__.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/__init__.py)
- [`tests/test_fixes.py:14`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/test_fixes.py#L14) → [`src/tailsft_rebuttal/resume.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/resume.py)
- [`tests/test_study.py:25`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/test_study.py#L25) → [`src/tailsft_rebuttal/__init__.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/__init__.py)
- [`tests/test_study.py:26`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/test_study.py#L26) → [`src/tailsft_rebuttal/resume.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/resume.py)
- [`tests/test_study.py:73`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/tests/test_study.py#L73) → [`src/tailsft_rebuttal/sft.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/sft.py)

## 10 · Maintenance review

1 reference cycles (strongly connected groups) · 0 byte-identical file groups of at least 1 KiB.

- Cycle · [`src/tailsft_rebuttal/grpo.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/grpo.py), [`src/tailsft_rebuttal/operations.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/operations.py), [`src/tailsft_rebuttal/reliability.py`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/reliability.py)

Of 415 named Python and JS/TS functions, 3 exceed 80 lines and 30 score above 15. The heuristic adds conditionals, loops, exception branches and logical expressions to a starting value of one.

- Length · [`run:418`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/grpo.py#L418) (104) · [`train:195`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/sft.py#L195) (98) · [`run:237`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/children.py#L237) (89)
- Branch score · [`tests:127`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/analysis.py#L127) (46) · [`run:237`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/children.py#L237) (46) · [`fleet:391`](https://github.com/33modeling/tailsft-rebuttal/blob/44008c3a10486011ead5322063a0b47e5c99d30f/src/tailsft_rebuttal/h100_ops.py#L391) (41)
