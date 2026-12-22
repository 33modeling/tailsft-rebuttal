"""Answer extraction and checking. Reward and evaluation use the same function.

parse_answer: the content of the last \\boxed{...} (or \\fbox{...}) with balanced braces, or None.
is_correct: math-verify (pinned in requirements-h100.txt) compares the gold answer with the extracted answer.
The paper scores with OLMES' math configuration and a "verifiable math grader"; this study uses one grader for every
arm, recorded as a deviation in docs/DESIGN.md.

grade_many runs the checks in worker processes with a hard limit per answer: a check that does not return in
`limit` seconds counts as wrong, is recorded, and its worker is replaced (math-verify's own SIGALRM timeout cannot
interrupt work inside one C call; offpolicy-misranking V9 X15 hang, 12-21)."""
from __future__ import annotations

import multiprocessing as mp
import os

HARD_SECONDS = float(os.environ.get("TAILSFT_REBUTTAL_VERIFY_SECONDS", "30"))


def parse_answer(text):
    if not text:
        return None
    best = None
    for key in ("\\boxed", "\\fbox"):
        start = text.rfind(key)
        if start < 0:
            continue
        i = start + len(key)
        while i < len(text) and text[i] == " ":
            i += 1
        if i >= len(text) or text[i] != "{":
            continue
        depth, j = 0, i
        while j < len(text):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        if depth != 0:
            continue
        if best is None or start > best[0]:
            best = (start, text[i + 1:j].strip())
    return best[1] if best else None


def _verify(gold, answer):
    from math_verify import parse, verify
    g = parse("$" + gold + "$")
    a = parse("$" + answer + "$")
    if not g or not a:
        return gold.strip() == answer.strip()
    return bool(verify(g, a))


def is_correct(gold, text):
    answer = parse_answer(text)
    if answer is None:
        return False
    if answer.strip() == str(gold).strip():
        return True
    try:
        return _verify(str(gold), answer)
    except Exception:
        return False


TEST_SLEEP = "__test_sleep__"   # tests only: a gold answer that makes the check hang


def _job(args):
    if args[0] == TEST_SLEEP:
        import time
        time.sleep(600)
    return is_correct(*args)


def grade_many(pairs, *, processes=16, limit=None, on_timeout=None):
    """pairs: [(gold, text)] -> [bool]. Each check gets `limit` seconds; on a timeout the pool is replaced."""
    limit = HARD_SECONDS if limit is None else limit
    out = [None] * len(pairs)
    todo = list(range(len(pairs)))
    ctx = mp.get_context("spawn")
    while todo:
        pool = ctx.Pool(processes)
        try:
            pending = [(i, pool.apply_async(_job, (pairs[i],))) for i in todo]
            todo = []
            for n, (i, res) in enumerate(pending):
                try:
                    out[i] = bool(res.get(timeout=limit))
                except mp.TimeoutError:
                    out[i] = False
                    if on_timeout:
                        on_timeout(i, pairs[i])
                    todo = [j for j, _ in pending[n + 1:] if out[j] is None]
                    break
        finally:
            pool.terminate()
            pool.join()
    return out
