# Design v1.0.0 (2026-12-22): TailSFT replication with the controls it lacks

## Claim under test
TailSFT (Malladi, Jelassi, Foster, Ash, Krishnamurthy; arXiv 2608.25756) leaves out of the SFT loss, in each
selection batch, the examples whose loss fell most below the base model's loss (margin l_t - l_0), with the left-out
fraction ramped from 0 to 0.5. On OLMo-3 7B with OpenMathInstruct-2 it reports higher pass@16 after SFT
(MATH-500 Level 5 66.42 -> 69.15, AIME 2022-2025 15.24 -> 18.31; OMEGA-500 32.80 -> 32.60) and higher pass@1 after GRPO
(Level 5 57.70 -> 60.26, AIME 14.40 -> 15.61; Tables 1, 2).

What the paper does not separate: (1) the ramp leaves out 25% of all example-gradients, so a gain could come from
training on fewer examples rather than from which examples are left out; there is no random left-out control with
the same count; (2) the base-model reference: the paper states its ablation does not establish it; (3) the selected
arm is the best of ten filter settings compared with one Standard run, with no second training seed (the +- in its
tables are over three evaluation seed sets of one training run); (4) a higher pass@16 with an equal or lower pass@1
can also come from a flatter sampling distribution, which the sampling temperature changes at no training cost;
(5) the code tables compare Standard at 3e-5 with TailSFT at 2e-5 (BigCode MBPP+ +4.14; +2.12 at matched 2e-5).

## Arms (SFT, OLMo-3 7B base, the paper's math setting, 3 training seeds unless noted)
| id | rule | left out | purpose |
|---|---|---|---|
| std | none | nothing | Standard SFT (f = 0) |
| tail | tail | ramp 0 -> 0.5 by smallest margin l_t - l_0 | TailSFT as published |
| rand | random | same count per selection batch, uniformly | is the margin rule needed? (H1) |
| cur | current | same count, smallest current loss l_t | is the base-model reference needed? (H1b) |
| std@0.75 | none | Standard's checkpoint after 75% of its steps (= the examples TailSFT trains on) | fewer examples (H2); constant learning rate, so no extra run |
| std at higher T | none | Standard sampled at T 1.1-1.3 (MATH-500), 0.7-0.9 (AIME) | matched pass@1 (H4) |
| lr grid | none / tail | 1e-5, 2e-5 (seed 1) | learning rate (H3, descriptive) |

Seeds: the training seed sets the data order (and the random draws of `rand`); the same seed gives the same order in
every arm, so arms are compared seed by seed.

GRPO (verl 0.6.1) from std, tail and rand of each seed (9 runs), the paper's settings; selected (mean-best validation)
and last checkpoints evaluated on MATH-500 and AIME; every exported checkpoint (each 18 steps) on MATH-500 Level 5.

## Settings copied from the paper (Appendix D)
- SFT: full fine-tuning, OLMo-3 chat template, assistant-only loss closed by the end token; sequence 4096; AdamW
  (0.9, 0.95), eps 1e-8, wd 0.1, clip 1.0; 3% linear warmup then constant 3e-5; 2 epochs; batch 64 = 8 x 2 x 4;
  selection batch 16 (all-gathered per-example losses, the same mask on every rank); token-mean loss over the
  optimizer batch; l_0 computed once with the base model and the same tokenization.
- Data: OpenMathInstruct-2 train_1M, sources math + augmented_math, MATH-500 exact-match decontamination, problem +
  solution <= 2048 tokens, 350k stratified subset, 95/5 split (paper: 332,500 / 17,500).
- GRPO: MATH-lighteval minus MATH-500 (11,396 / 600), prompt 512, response 4096, 3 epochs, n = 4, T 1.0, actor lr
  2e-5, batch 128, mini-batch 128, no KL, mean-best checkpoint on validation.
- Evaluation: MATH-500 T 1.0 top-p 1.0 16 samples, 8192 tokens, context 16384 (Level-5 subset 134 and all 500);
  AIME 2022-2025 T 0.6 top-p 0.95 32 samples, 8192; OMEGA-500 T 1.0 16 samples, 4096 tokens, context 8192;
  three evaluation seed sets; unbiased pass@k.

## Deviations (not given in the paper or not reproducible as written)
- Grader: math-verify 0.9.0 on the last \boxed{} for reward and evaluation (paper: OLMES math scoring and "the
  verifiable math grader"). One grader for every arm.
- Sampling seed of the 350k subset: 42 (the paper states 42 only for the code data).
- Weight decay not applied to biases and norm weights; attention sdpa (no flash-attn); bf16 compute, fp32 master
  weights (FSDP2).
- GRPO values the paper does not give are verl defaults: clip 0.2, token-mean loss, wd 0.01, no warmup; validation
  group n = 4 at T 1.0; checkpoints every 18 steps (the paper: "periodically").
- GRPO forward passes (changed 2026-12-25, before any run): attention sdpa, padding kept, 4 rows per GPU and pass
  (`micro_batch_per_gpu`), in place of `tokens_per_gpu` 24576 with verl's dynamic batches. Reason: verl's default
  attention and its padding removal both need flash-attn, which is not installed, and dynamic batches count tokens
  without padding, so about 32 rows padded to 4,608 positions went into one pass (estimated above 80 GB). verl takes the
  token mean inside each pass and averages the passes by rows, so the pass size is part of the objective; it is the
  same in every arm. Batch, mini-batch, n, learning rate, epochs, seeds and checkpoints are unchanged.
- Family decision (clarified 2026-12-25, before any run): "equivalent" for H1, H1b and H2 in the report is the
  Holm-adjusted TOST p < 0.05, as registered; the unadjusted 90%-interval answer is printed as `equivalent_unadjusted`.
  A test of the family that has no inputs yet counts as p = 1.
- Prompt separator "\n\n" before the instruction, as in the saumyamalik/omega-500 messages.

## Hypotheses and analysis
configs/prereg.json (registered before any run). Primary metric: mean of MATH-500 Level-5 and AIME pass@16.
H0 replication (one-sided bootstrap); H1 tail vs rand, H1b tail vs cur, H2 tail vs std@0.75: TOST with margin
1.5 pp (Holm over the three); H3 descriptive; H4 non-inferiority of temperature-matched Standard; H5 after GRPO.
Bootstrap over training seeds (paired) and problems. Secondary: MATH-500 all levels, OMEGA-500.
Also recorded for every arm: what each rule leaves out (ids, current loss, margin per selection batch in
runs/sft/<run>/steps.jsonl), so the overlap between the tail and random left-out sets and the kind of examples
TailSFT drops (source, length, base-model loss) can be measured.

## Cost (estimate before any run; to be replaced by measured GPU hours from the report)
| part | runs | GPU-h each | GPU-h |
|---|---|---|---|
| base-model loss l_0 | 1 | 4 | 4 |
| SFT 7B full, 2 x 332.5k examples (~2.9e8 tokens) | 16 | 15-25 | 240-400 |
| evaluations of SFT checkpoints (m500 + aime + omega, temperatures, std@0.75, base) | 72 tasks | 1-5 | 150-250 |
| GRPO 267 steps x 512 responses <= 4096 tokens | 9 | 80-150 | 720-1,350 |
| evaluations after GRPO (sel, last, curves) | 27 tasks | 1-5 | 60-120 |
| total | | | 1,200-2,100 |
The SFT part (H0-H4) finishes first (about 400-650 GPU-h); GRPO is queued after it. The GRPO step time is the
largest uncertainty (rollouts of up to 4096 tokens).

## Run
Every node: `bash scripts/run.sh`; `bash scripts/run.sh status`; `bash scripts/run.sh report` (one .txt). One worker
per node; each task uses all GPUs of the node. The number of GPUs sets the microbatch of SFT and the data split of
GRPO, so a node with a broken GPU is refused instead of running on the others. Nodes whose driver CUDA is below 12.8 stop at the node check
(vLLM 0.11.0 needs torch 2.8.0 cu128).

## Not verified on this PC
No model is downloaded here. The FSDP2 path (CUDA, 8 ranks), vLLM generation and the verl run are exercised only on
the cluster; the CPU tests run the same SFT step, save and resume code on one CPU rank with a tiny random model, and
the evaluation task with a stand-in generator. The GRPO settings were composed against the config files of verl 0.6.1
and the package list was resolved on 2026-12-25; the memory use of the GRPO passes is an estimate.
