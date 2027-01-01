# tailsft-rebuttal (TailSFT 재현과 대조 실험): 실험 현황 기록

`python3 scripts/progress.py update`가 쓰는 파일이다. 손으로 고치지 않는다.

## 지금까지

- **계획된 작업 144개. 완료 수는 확인되지 않음**
- 완료 수의 근거: 없음. 이 PC에 도착한 클러스터 보고서가 없다. 완료 0개라는 뜻이 아니다.
- 세는 단위: 작업 1개 = `status`의 작업 하나(노드 하나의 모든 GPU 사용).
- 마지막 갱신: 2027-01-01 09:19 KST

## 현황을 답할 때

1. 클러스터 노드에서는 `bash scripts/run.sh status`를 실행하고 `runs/progress/LIVE.md`를 읽는다. 그 숫자가 이 파일보다 우선한다.
2. PC에서는 이 파일을 읽고, 완료 수의 근거 시각을 함께 말한다.
3. `?`와 `확인 안 됨`은 0이 아니다. 모르는 값은 모른다고 말한다.

## 막힌 작업과 할 일

- 보고된 것 없음

## 묶음별

| 묶음 | 내용 | 완료/전체 | 남음 | 실행 중 | 실패 | 상태 |
|---|---|---:|---:|---:|---:|---|
| prep | 데이터 준비, 기본 모델 loss | ?/2 | ? | ? | ? | 확인 안 됨 |
| pilot | 답 형식 확인(통과해야 평가 시작) | ?/1 | ? | ? | ? | 확인 안 됨 |
| sft | SFT 학습: std·tail·rand·cur | ?/16 | ? | ? | ? | 확인 안 됨 |
| grpo | SFT 뒤 GRPO 학습 | ?/9 | ? | ? | ? | 확인 안 됨 |
| eval-base | 기본 모델 평가 | ?/3 | ? | ? | ? | 확인 안 됨 |
| eval-sft | SFT 모델 평가 | ?/68 | ? | ? | ? | 확인 안 됨 |
| eval-grpo | GRPO 모델 평가 | ?/45 | ? | ? | ? | 확인 안 됨 |

## push 기록 (최근 15개, 전체는 `docs/progress/history.jsonl`)

| 시각 | 계획 | 완료 | 남음 | 실패 | 계획 변화 | 바꾼 내용 |
|---|---:|---:|---:|---:|---|---|
| 2027-01-01 09:19 KST | 144 | ? | ? | ? | 없음 | README와 코드 구조도에서 모듈 간 연결과 참조 위치를 갱신했다. 실험 코드와 측정값은 그대로다. |
| 2026-12-31 11:06 KST | 144 | ? | ? | ? | 없음 | 진행 기록 파일을 다른 두 저장소와 같게 갱신 |
| 2026-12-30 03:04 KST | 144 | ? | ? | ? | 없음 | Queue, lease, storage and settings gaps from past cluster incidents closed, each with a regression test (CPU only) |
| 2026-12-30 01:40 KST | 144 | ? | ? | ? | 없음 | GPU check before tasks and after failures; node faults are not counted (CPU tests with a fake GPU only) |
| 2026-12-30 01:25 KST | 144 | ? | ? | ? | 없음 | SFT 저장에 순위별 난수와 학습 입력 검증을 더했다. 독립 추론 요청만 메모리 부족 시 분할하고 중복·누락, 보상과 표, 예산, 재현 기록을 확인한다. 기존 CPU 시험 131건 중 130건 통과 후 시험 스레드 대기 경합을 고쳤다. 집중 79건과 최종 40회 통과. 작업 사본 검사 C4·C19 경고, 원격 분리본은 별도 GPU 검사 모듈 미반영으로 C18 실패. 실제 H100 실측은 없다. |
| 2026-12-30 00:45 KST | 144 | ? | ? | ? | 없음 | 훈련 중 SFT·GRPO 저장본 두 세대를 해시로 확인하고 종료 요청 시 갱신 경계에서 저장한다. 훈련 보상과 고정 검증 보상을 따로 검증하며 재배정 시 미완료 평가·채점만 재개한다. 기존 CPU 114건 중 출력 순서 1건을 수정하고 신규 17건을 포함한 58건을 다시 확인했다. 작업 사본 사전 검사 통과. 별도 GPU 변경은 미커밋으로 C4·C18 경고가 남고 분리본에는 C18 모듈이 없다. H100·실제 verl 실측은 없다. |
| 2026-12-29 23:52 KST | 144 | ? | ? | ? | 없음 | GRPO 가중치와 검증 문제별 생성 수를 확인한 뒤에만 원본을 정리한다. 빈 설치 잠금은 5분 후 회수하고 이전 소유자의 갱신·삭제를 차단한다. CPU 집중 시험 29건 통과. 실제 H100 측정은 확인되지 않았다. |
| 2026-12-29 22:44 KST | 144 | ? | ? | ? | 없음 | 작업자 종료 코드를 보존한다. 재접속한 경우에도 중단·대기 작업이 남으면 미완료 수를 알리고 종료 코드 4를 반환한다. CPU 종료·재접속 검사 7건과 공통 사전 검사 17건 통과. H100 실측은 확인되지 않았다. |
| 2026-12-29 22:31 KST | 144 | ? | ? | ? | 없음 | GRPO 조기 종료 때 복원용 파일을 보존하고 손상된 단계 기록은 마지막 확인본에서 복구한다. SFT는 마지막 모델과 기록이 맞으면 재학습 없이 끝낸다. CPU 경계 검사 10건 통과. H100 실측은 확인되지 않았다. |
| 2026-12-29 22:12 KST | 144 | ? | ? | ? | 없음 | Ending a hung task also ends the ranks torchrun started in their own sessions, which kept the GPU memory; a takeover or release that was cut off no longer blocks the task or ends the worker |
| 2026-12-29 21:56 KST | 144 | ? | ? | ? | 없음 | Hung GPU children are ended after 2 silent hours and counted as a failure; every run.sh start reopens STOPPED tasks (at most 2 times per code), retry-failed removed |
| 2026-12-29 19:47 KST | 144 | ? | ? | ? | 없음 | AGENTS.md lists tasks to try with a local model on a new computer |
| 2026-12-29 00:11 KST | 144 | ? | ? | ? | 없음 | 현황 기록 추가: push마다 PROGRESS.md, 클러스터 status마다 LIVE.md |
