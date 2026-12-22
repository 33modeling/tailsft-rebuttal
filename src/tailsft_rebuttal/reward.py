"""verl custom reward (custom_reward_function.path points at this file): 1.0 when the response's last \\boxed{}
answer matches the gold answer under the study's grader, else 0.0 (arXiv 2608.25756, Appendix D.2.1)."""
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parents[1])
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from tailsft_rebuttal.grader import is_correct  # noqa: E402


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    return 1.0 if is_correct(str(ground_truth), solution_str) else 0.0
