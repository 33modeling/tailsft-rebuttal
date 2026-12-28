"""What scripts/progress.py needs to know about this repository. A new task kind needs one line in GROUPS."""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TITLE = "tailsft-rebuttal (TailSFT 재현과 대조 실험)"
UNIT = "작업 1개 = `status`의 작업 하나(노드 하나의 모든 GPU 사용)."
LIVE = "runs/progress/LIVE.md"
PATHS = ("src", "configs")
GROUPS = (
    ("prep", "데이터 준비, 기본 모델 loss"),
    ("pilot", "답 형식 확인(통과해야 평가 시작)"),
    ("sft", "SFT 학습: std·tail·rand·cur"),
    ("grpo", "SFT 뒤 GRPO 학습"),
    ("eval-base", "기본 모델 평가"),
    ("eval-sft", "SFT 모델 평가"),
    ("eval-grpo", "GRPO 모델 평가"),
)


def stage_of(t):
    """(stage id, group) of a task."""
    if t["kind"] != "eval":
        group = {"init_ce": "prep"}.get(t["kind"], t["kind"])
        return t["kind"], group
    source = str(t.get("model", "")).split(":")[0]
    if source == "pilot":
        return "pilot", "pilot"
    return f"eval-{source}-{t['bench']}", f"eval-{source}"


def rows(tasks, states):
    """One row per stage. states: task id -> DONE, RUNNING, FAILED or another word of the status screen."""
    out = {}
    for t in tasks:
        sid, group = stage_of(t)
        r = out.setdefault(sid, {"id": sid, "label": sid, "group": group, "total": 0, "done": 0, "running": 0, "failed": 0,
                                 "exp_total": None, "exp_done": None})
        r["total"] += 1
        for word, key in (("DONE", "done"), ("RUNNING", "running"), ("FAILED", "failed")):
            r[key] += states.get(t["id"]) == word
    return list(out.values())


def plan():
    sys.path.insert(0, str(REPO / "src"))
    from tailsft_rebuttal import study
    cfg = json.loads((REPO / "configs" / "experiment.json").read_text(encoding="utf-8"))
    keep = ("id", "label", "group", "total", "exp_total")
    return [{k: r[k] for k in keep} for r in rows(study.build(cfg["study"]), {})]
