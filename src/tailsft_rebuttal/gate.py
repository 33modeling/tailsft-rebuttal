"""모델 출력 파싱 단계의 조기 중단 (패턴 출처: sft-diffusion-rl 87dc520 src/sdrl/grid.py early_annotation_stop).

막는 사고: SDRL-003(Planned Diffusion 주석 25.5% → 28.3%, 6,828행을 다 돈 뒤에야 50% 미달을 앎, PlannedStop 2회·716 작업 대기),
GEMMA-003~007, 5779d3e, V9-001. POLICY R2.
지금까지 행의 통과 비율의 95% Wilson 상한이 등록 기준보다 낮으면(행 min_rows 개 이상) 거절 이유 상위와 함께 멈춘다.
"""
from __future__ import annotations

import math

MIN_ROWS = 100


def wilson_upper(kept, n, z=1.96):
    if n == 0:
        return 1.0
    p = kept / n
    centre = p + z * z / (2 * n)
    spread = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return min(1.0, (centre + spread) / (1 + z * z / n))


class GateStop(Exception):
    """기준을 못 넘을 것이 분명해 멈춤. 같은 코드로 다시 돌려도 같으므로 실패로 센다."""


def early_stop(rows, min_ok, min_rows=MIN_ROWS):
    """rows: [{"ok": bool, "reason": str}]. 멈춰야 하면 메시지, 아니면 None."""
    n = len(rows)
    kept = sum(bool(r["ok"]) for r in rows)
    if n < min_rows or wilson_upper(kept, n) >= min_ok:
        return None
    reasons = {}
    for r in rows:
        if not r["ok"]:
            key = str(r.get("reason", "?")).split(":")[0]
            reasons[key] = reasons.get(key, 0) + 1
    top = ", ".join(f"{k} {v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])[:4])
    return (f"stopped early: {kept} of the first {n} rows passed ({100 * kept / n:.1f}%, upper 95% bound "
            f"{100 * wilson_upper(kept, n):.1f}%) < required {100 * min_ok:.0f}%; rejected: {top}. "
            f"Read the raw answers, fix the parser or prompt, then start run.sh again")
