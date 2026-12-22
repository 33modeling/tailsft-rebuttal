"""verl custom reward (custom_reward_function.path points at this file): 1.0 when the response's last \\boxed{}
answer matches the gold answer under the study's grader, else 0.0 (arXiv 2608.25756, Appendix D.2.1).
The check runs in a separate process with a hard time limit (grader.HardChecker): a check that hangs counts as 0.0
instead of stopping the GRPO run."""
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tailsft_rebuttal.grader import HardChecker  # noqa: E402

_CHECK = HardChecker()


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return 1.0 if _CHECK(str(ground_truth), solution_str) else 0.0
