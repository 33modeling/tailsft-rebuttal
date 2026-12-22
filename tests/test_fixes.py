"""Fixes of 12-22: torchrun stop exit code, stop token ids, hard limit of the GRPO reward."""
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tailsft_rebuttal import children, grader, prompts, tasks  # noqa: E402
from tailsft_rebuttal.resume import Interrupted  # noqa: E402


class TorchrunStopTest(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())

    def torchrun(self, body):
        script = self.dir / "w.py"
        script.write_text(body)
        return [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1", str(script)]

    def test_saved_stop_is_interrupted_not_failure(self):
        argv = self.torchrun("import json,sys,pathlib\n"
                             f"pathlib.Path({str(self.dir)!r}, 'STOPPED.json').write_text(json.dumps({{'step': 3}}))\n"
                             "sys.exit(75)\n")
        with self.assertRaises(Interrupted):
            tasks.run_torchrun(self.dir, argv, grace=60, poll=0.2)

    def test_failure_without_marker_is_failure(self):
        (self.dir / "STOPPED.json").write_text("{}")          # left by an earlier start: removed before launch
        argv = self.torchrun("import sys\nsys.exit(3)\n")
        with self.assertRaises(RuntimeError) as cm:
            tasks.run_torchrun(self.dir, argv, grace=60, poll=0.2)
        self.assertNotIsInstance(cm.exception, Interrupted)


class StopIdsTest(unittest.TestCase):
    class Tok:
        def __init__(self, vocab, unk=None):
            self.vocab, self.unk_token_id = vocab, unk

        def convert_tokens_to_ids(self, t):
            return self.vocab.get(t, self.unk_token_id)

    def test_missing_im_end_is_left_out(self):
        self.assertEqual(prompts.stop_token_ids(self.Tok({"<|endoftext|>": 100257})), [100257])
        self.assertEqual(prompts.stop_token_ids(self.Tok({"<|endoftext|>": 5}, unk=9)), [5])
        self.assertEqual(prompts.stop_token_ids(self.Tok({"<|endoftext|>": 5, "<|im_end|>": 6})), [5, 6])

    def test_no_eos_refuses(self):
        with self.assertRaises(ValueError):
            prompts.stop_token_ids(self.Tok({"<|im_end|>": 6}))


class HardCheckerTest(unittest.TestCase):
    def test_hang_counts_wrong_and_next_check_works(self):
        c = grader.HardChecker(limit=5)
        try:
            self.assertFalse(c("1", "no box here"))
            self.assertIsNone(c.proc)                           # decided without the process
            self.assertTrue(c("7", "so \\boxed{7}"))
            t = time.monotonic()
            self.assertFalse(c(grader.TEST_SLEEP, "\\boxed{1}"))
            self.assertLess(time.monotonic() - t, 20)
            self.assertEqual(c.timeouts, 1)
            self.assertTrue(c("7", "so \\boxed{7}"))            # a new process answers
        finally:
            c.close()

    def test_pickles_without_process(self):
        import pickle
        c = grader.HardChecker(limit=5)
        try:
            self.assertTrue(c("7", "so \\boxed{7}"))
            d = pickle.loads(pickle.dumps(c))
            self.assertIsNone(d.proc)
            self.assertEqual(d.limit, 5)
            self.assertTrue(d("7", "so \\boxed{7}"))
            d.close()
        finally:
            c.close()


if __name__ == "__main__":
    unittest.main()
