# tailsft-rebuttal · Code and operations

[README](../README.md) · [SVG](./code-atlas.svg) · [Git `be8bbdfb3c`](https://github.com/33modeling/tailsft-rebuttal/tree/be8bbdfb3c2599ead0442ed087503f3bdc5fec71)

Selected 32 of 32 candidate files. Links open that exact revision. This is a static analysis.

![tailsft-rebuttal · Maintenance review](./code-atlas.svg)

## 01 · Data flow

Each site is independent. Follow the calls to check whether they share the same data.

- **Input** · `parse_args` [`src/tailsft_rebuttal/__main__.py:35`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/__main__.py#L35) · `read_json` [`src/tailsft_rebuttal/evaluate.py:19`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/evaluate.py#L19)
- **Process** · `parse_args` [`src/tailsft_rebuttal/__main__.py:35`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/__main__.py#L35) · `json.loads` [`src/tailsft_rebuttal/evaluate.py:63`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/evaluate.py#L63)
- **Storage** · `write_text` [`src/tailsft_rebuttal/__main__.py:48`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/__main__.py#L48) · `write_text` [`src/tailsft_rebuttal/sft.py:193`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/sft.py#L193)
- **Output** · `print` [`src/tailsft_rebuttal/__main__.py:39`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/__main__.py#L39) · `print` [`src/tailsft_rebuttal/evaluate.py:128`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/evaluate.py#L128)

## 02 · Call sequence

[`src/tailsft_rebuttal/__main__.py:24`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/__main__.py#L24) · `main` · Call sites

1. [`ArgumentParser:25`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/__main__.py#L25)
2. [`add_argument:26`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/__main__.py#L26)
3. [`add_subparsers:28`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/__main__.py#L28)
4. [`add_parser:29`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/__main__.py#L29)
5. [`parse_args:35`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/__main__.py#L35)
6. [`holder:37`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/__main__.py#L37)

Listed in source order. Branches, nesting and asynchronous calls can change runtime order.

## 03 · Change impact

Inspect direct dependents and reachable tests before editing. Totals include transitive dependents.

- **[`src/tailsft_rebuttal/resume.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/resume.py)** · Dependents 18 · [`src/tailsft_rebuttal/__main__.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/__main__.py), [`src/tailsft_rebuttal/analysis.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/analysis.py), [`src/tailsft_rebuttal/children.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/children.py), [`src/tailsft_rebuttal/data.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/data.py) …
  - Tests · [`tests/test_broken_node.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/tests/test_broken_node.py), [`tests/test_first_run_bugs.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/tests/test_first_run_bugs.py), [`tests/test_fixes.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/tests/test_fixes.py) …
- **[`src/tailsft_rebuttal/lease.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/lease.py)** · Dependents 15 · [`src/tailsft_rebuttal/__main__.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/__main__.py), [`src/tailsft_rebuttal/children.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/children.py), [`src/tailsft_rebuttal/evaluate.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/evaluate.py), [`src/tailsft_rebuttal/export.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/export.py) …
  - Tests · [`tests/test_broken_node.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/tests/test_broken_node.py), [`tests/test_first_run_bugs.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/tests/test_first_run_bugs.py), [`tests/test_study.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/tests/test_study.py) …
- **[`src/tailsft_rebuttal/children.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/children.py)** · Dependents 10 · [`src/tailsft_rebuttal/evaluate.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/evaluate.py), [`src/tailsft_rebuttal/gen.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/gen.py), [`src/tailsft_rebuttal/grpo.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/grpo.py), [`src/tailsft_rebuttal/initce.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/initce.py) …
  - Tests · [`tests/test_study.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/tests/test_study.py)
- **[`src/tailsft_rebuttal/data.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/data.py)** · Dependents 9 · [`src/tailsft_rebuttal/evaluate.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/evaluate.py), [`src/tailsft_rebuttal/initce.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/initce.py), [`src/tailsft_rebuttal/sft.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/sft.py), [`src/tailsft_rebuttal/tasks.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/tasks.py) …
  - Tests · [`tests/test_study.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/tests/test_study.py)
- **[`src/tailsft_rebuttal/prompts.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/prompts.py)** · Dependents 12 · [`src/tailsft_rebuttal/data.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/data.py), [`src/tailsft_rebuttal/evaluate.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/evaluate.py), [`src/tailsft_rebuttal/export.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/export.py), [`src/tailsft_rebuttal/gen.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/gen.py) …
  - Tests · [`tests/test_study.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/tests/test_study.py)

## 04 · Architecture

The [structure map](./code-structure.svg) locates modules and declarations.

- [`src/tailsft_rebuttal/__main__.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/__main__.py) → imports [`src/tailsft_rebuttal/lease.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/lease.py) · imports [`src/tailsft_rebuttal/status.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/status.py) · imports [`src/tailsft_rebuttal/tasks.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/tasks.py)
- [`src/tailsft_rebuttal/tasks.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/tasks.py) → imports [`src/tailsft_rebuttal/children.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/children.py) · imports [`src/tailsft_rebuttal/data.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/data.py) · imports [`src/tailsft_rebuttal/initce.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/initce.py)
- [`src/tailsft_rebuttal/initce.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/initce.py) → imports [`src/tailsft_rebuttal/lease.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/lease.py) · imports [`src/tailsft_rebuttal/resume.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/resume.py) · imports [`src/tailsft_rebuttal/data.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/data.py)
- [`run:228`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/tasks.py#L228) → calls [`run_example:76`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/tasks.py#L76) · calls [`task_dir:32`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/tasks.py#L32) · calls [`_start_real:123`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/tasks.py#L123)

## 05 · Repository references

No displayable direct references in sampled code, configuration or README.

## 06 · Storage and schema

No CREATE TABLE declarations found in scope. An ORM or external database may still exist.

- **Storage** · `write_text` [`src/tailsft_rebuttal/__main__.py:48`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/__main__.py#L48) · `write_text` [`src/tailsft_rebuttal/sft.py:193`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/sft.py#L193)

## 07 · Build and release

Declaration order by file. Verify deployment status in the remote run history.

- [`requirements-h100.txt`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/requirements-h100.txt) · [`requirements-h100.txt:1`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/requirements-h100.txt#L1)

## 08 · Keeping this map current

The owner’s local updater checks new default branch commits and refreshes diagrams when inputs change. Manual edits to managed sections or a branch change stop automatic publication.

This repository requires a dedicated preflight. The updater prepares a review copy only.

## 09 · Test evidence

5 candidate test files · 5 files directly referenced from tests. Static references do not measure execution or coverage.

Line coverage unknown. No usable coverage-summary.json at the root or in coverage/.

[`tests/test_broken_node.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/tests/test_broken_node.py), [`tests/test_first_run_bugs.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/tests/test_first_run_bugs.py), [`tests/test_fixes.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/tests/test_fixes.py), [`tests/test_study.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/tests/test_study.py), [`tests/test_template.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/tests/test_template.py)

- [`tests/test_fixes.py:13`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/tests/test_fixes.py#L13) → [`src/tailsft_rebuttal/__init__.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/__init__.py)
- [`tests/test_fixes.py:14`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/tests/test_fixes.py#L14) → [`src/tailsft_rebuttal/resume.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/resume.py)
- [`tests/test_study.py:24`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/tests/test_study.py#L24) → [`src/tailsft_rebuttal/__init__.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/__init__.py)
- [`tests/test_study.py:25`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/tests/test_study.py#L25) → [`src/tailsft_rebuttal/resume.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/resume.py)
- [`tests/test_study.py:72`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/tests/test_study.py#L72) → [`src/tailsft_rebuttal/sft.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/sft.py)
- [`tests/test_study.py:347`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/tests/test_study.py#L347) → [`src/tailsft_rebuttal/data.py`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/data.py)

## 10 · Maintenance review

0 reference cycles (strongly connected groups) · 0 byte-identical file groups of at least 1 KiB.

Of 204 named Python and JS/TS functions, 1 exceed 80 lines and 9 score above 15. The heuristic adds conditionals, loops, exception branches and logical expressions to a starting value of one.

- Length · [`train:175`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/sft.py#L175) (90) · [`tests:125`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/analysis.py#L125) (79) · [`run:119`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/evaluate.py#L119) (61)
- Branch score · [`tests:125`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/analysis.py#L125) (46) · [`train:175`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/sft.py#L175) (31) · [`run:80`](https://github.com/33modeling/tailsft-rebuttal/blob/be8bbdfb3c2599ead0442ed087503f3bdc5fec71/src/tailsft_rebuttal/children.py#L80) (30)
