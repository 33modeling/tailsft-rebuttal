"""Answer extraction and checking. Reward and evaluation use the same function.

parse_answer: the content of the last \\boxed{...} (or \\fbox{...}) with balanced braces, or None.
is_correct: math-verify (pinned in requirements-h100.txt) compares the gold answer with the extracted answer.
The paper scores with OLMES' math configuration and a "verifiable math grader"; this study uses one grader for every
arm, recorded as a deviation in docs/DESIGN.md.

grade_many runs the checks in worker processes with a hard limit per answer: a check that does not return in
`limit` seconds counts as wrong, is recorded, and its worker is replaced (math-verify's own SIGALRM timeout cannot
interrupt work inside one C call; offpolicy-misranking V9 X15 hang, 12-21). HardChecker does the same one answer at a
time for the GRPO reward."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import select
import subprocess
import sys
import threading
import time
from pathlib import Path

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


def version():
    """Changes when this file or math-verify changes: saved scores of another version are computed again."""
    import hashlib
    from importlib import metadata
    try:
        mv = metadata.version("math-verify")
    except metadata.PackageNotFoundError:
        mv = "none"
    return hashlib.sha256(Path(__file__).read_bytes() + mv.encode()).hexdigest()[:16]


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


SRC = str(Path(__file__).resolve().parents[1])


class HardChecker:
    """is_correct in a separate process with a hard limit per answer, for callers that check one answer at a time
    (the GRPO reward inside verl). A check that does not answer in `limit` seconds counts as wrong, is logged to
    stderr, and the process is killed and started again at the next call. Answers without a boxed expression are
    decided here without the process."""

    def __init__(self, limit=None):
        self.limit = HARD_SECONDS if limit is None else limit
        self.proc, self.timeouts, self.lock = None, 0, threading.Lock()

    def _start(self):
        env = dict(os.environ, PYTHONPATH=SRC + os.pathsep + os.environ.get("PYTHONPATH", ""))
        self.proc = subprocess.Popen([sys.executable, "-m", "tailsft_rebuttal.grader", "--serve"], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, env=env, text=True, bufsize=1)

    def _kill(self):
        if self.proc is not None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=30)
            except Exception:  # noqa: BLE001 - gone already
                pass
        self.proc = None

    def __call__(self, gold, text):
        if parse_answer(text) is None:
            return False
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self._start()
            try:
                self.proc.stdin.write(json.dumps([str(gold), text]) + "\n")
                self.proc.stdin.flush()
                ready, _, _ = select.select([self.proc.stdout], [], [], self.limit)
                line = self.proc.stdout.readline() if ready else ""
            except (BrokenPipeError, OSError):
                line = ""
            if line:
                return bool(json.loads(line))
            self.timeouts += 1
            print(f"[grader] check gave no answer in {self.limit:g} s (timeouts so far {self.timeouts}); counted wrong; "
                  f"gold {str(gold)[:80]!r} answer tail {text[-200:]!r}", file=sys.stderr, flush=True)
            self._kill()
            return False

    def close(self):
        with self.lock:
            self._kill()

    def __getstate__(self):          # verl may pickle the reward function (cloudpickle by value): no lock, no process
        return {"limit": self.limit}

    def __setstate__(self, state):
        self.__init__(state["limit"])


def serve():
    """--serve: one JSON line [gold, text] in, one JSON line true/false out. Library output goes to stderr."""
    out = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    sys.stdout = sys.stderr
    for line in sys.stdin:
        gold, text = json.loads(line)
        if gold == TEST_SLEEP:
            time.sleep(600)
        out.write(json.dumps(bool(is_correct(gold, text))) + "\n")


if __name__ == "__main__" and "--serve" in sys.argv:
    serve()
