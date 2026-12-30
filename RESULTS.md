# Results log (newest last)

## 2026-12-30 pre-flight (inspect/inspect_model.log, rerun on screen)
- 28 layers x 3072 channels; MLP 264,241,152 / 751,632,384 params (35.2 %).
- Negative fraction of gated activation on one prompt: 0.506.
- One 10-token prompt vs FP32: FP16 max |logit diff| 0.158, argmax agreement 1.0; BF16 0.233, 0.9.

## 2026-12-30 instrumentation validation (validate.py, CPU, 1 GSM8K item)
- mean|a|, RMS, downstream match brute force (rtol 1e-4). Gradient: autograd -0.018926, finite difference -0.018888. Mask OK.

## 2026-12-30 checks (check.py)
- Reference solutions passing in sandbox: HumanEval 164/164, MBPP test 200/200.

## 2026-12-30 baseline
- Discarded first start: math/knowledge prompts had the instruction after the content. Stopped before finishing, prompts changed.
- Corrected run in progress: results/baseline.json, results/baseline.log, results/gpu_baseline.csv (telemetry starts after the run did),
  results/manifests/baseline_*.json (taken after launch). Two unrelated Python workers hold GPU memory, so latency is not publication grade.
- 11:11 corrected run FAILED: CUDA OOM in math generation at batch 16 (results/baseline_oom_bs16.log). No accuracy produced.
  Rerun at batch 8 with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; batch 8 is fixed for all later conditions.
- 2026-12-30 11:14:01: user freed the GPU; the two unrelated Python workers were already gone when checked (nothing stopped by me). Batch stays 8. Latency still to be re-measured in one clean pass.
- 2026-12-30 11:20:20 pipeline queued behind baseline (run_all.sh): collect (3-item smoke, then full) -> analyze -> ablate loss (493 conditions) -> ablate generate (73). Conditions are resumable.
- 2026-12-30 11:22:21 second baseline run FAILED in the code set: OOM after an Ollama model (2.2 GB) loaded mid-run (results/baseline_oom_ollama.log). Math finished and is kept (batch 8). Code sets now batch 4; OOM waits and retries. Pipeline correctly did not start.
- 2026-12-30 11:23:55 user asked to block Ollama: the job now reserves free VRAM at load (common.load), so other programs cannot take GPU memory mid-run. Pipeline restarted; finished eval sets are kept.
- 2026-12-30 11:25:53 pipeline relaunched (run_all.sh, baseline resumes from saved math). validate.py re-passed after collector retry change.
- 2026-12-30 11:28:56 report.py written and tested on planted effects (test_report.py). Run after ablation: python report.py loss|generate.

## 2026-12-30 baseline, complete (results/baseline.json)
| set | n | accuracy | teacher-forced loss |
|---|---|---|---|
| GSM8K | 200 | 0.625 | 1.521 |
| MBPP test | 200 | 0.265 | 1.920 |
| TriviaQA | 300 | 0.093 (28 correct: below the accuracy gate) | 6.174 |
| HumanEval | 164 | 0.396 | 0.384 (gold response repeats the prompt; not comparable with other sets) |

## 2026-12-30 activations and importance (results/activations, results/importance.json)
- analyze.py first FAILED (a set covered >50 % of a layer, no same-size control). Now such controls stay short and are flagged
  (shared@0.25 only, 56 of 21504); a short control cannot count as success.
- mean|a| vs downstream top sets: Jaccard 0.84-0.97. grad*act vs either: 0.26-0.48 (1 % and 5 %).
- Top grad*act sets overlap between tasks: Jaccard 0.11-0.20 at 1 %, 0.18-0.29 at 5 % (chance 0.005, 0.026).
- Selective sets concentrate in late layers (knowledge 5 %: 821 of 3072 channels in layer 27).
- These are activation observations only; no causal claim.

## 2026-12-30 speed change (bench.py, results/bench.log)
- Loss now batched 16, lm_head on answer positions only. Max |batched - single| over 32 items per set <= 4.1e-05.
- Generation batch 8/4 -> 16 (HumanEval 8). The generate stage re-runs `original` at the new batch and report.py prints it
  against baseline.json; conditions are compared with that `original`, never with the batch-8 baseline.
- 2 unbatched loss conditions moved to results/discarded/ablation_loss_unbatched and rerun.
- 2026-12-30 12:26:52 batched loss first failed (one 2196-token MBPP item x16). Batches now sized by length; full condition 38 s, set means equal baseline.json to 4 dp (results/bench_full.log).

### 2026-12-30 14:05, preliminary interim look (122/601 loss conditions; rules unchanged)
Raw: results/ablation_loss/*@0.005.json, computed with report.analyse (Holm over this level only; no files written by it). Only 0.5% (430 channels), teacher-forced loss, not accuracy. Selective grad sets, own-task loss increase (matched random, 5 seeds): math +0.516 (+0.026), code +1.039 (+0.047), knowledge +2.045 (+0.175); other-task increases from those sets all <= +0.04. HumanEval loss, code set: +0.101 (+0.012). Highest-activation sets damage all tasks (not specific). Not a success verdict.

### 2026-12-30, Experiment E instrumentation: prune.py (CPU, FP32)
Sliced model vs masked model on 9 eval prompts, 3 masks (430 / 4301 / 21504 channels): argmax agreement 1.0, max logit diff <= 1.3e-4; parameters -0.18% / -1.76% / -8.79%. Raw: results/prune_check.json. This checks the slicing only: says nothing about quality; latency, VRAM and file size not yet measured (needs idle GPU).
- 2026-12-30 16:55: run paused at user's request, 344/601 loss conditions saved; resume with run_all.sh (finished ones are skipped).

### 2026-12-30 18:55, second interim look (500/601; loss only; rules unchanged)
Grad-selective own-task loss increase (random) at 2/5/10%: math +0.74(+0.02) +1.15(-0.00) +1.58(-0.12); code +1.38(+0.06) +2.03(+0.18) +2.80(+0.23); knowledge +3.55(+0.38) +4.61(+0.41) +4.52(+0.52). Cross-task damage grows with size: code set on knowledge +0.78 at 5% (random 0.49), +1.94 at 10% (random 1.24). Not a final verdict.

### 2026-12-30 20:04, loss stage COMPLETE (601/601). Raw: results/ablation_loss/, results/summary_loss.csv, results/verdicts_loss.json
Pre-declared criterion (beats matched random with Holm p<0.05 and beats both other tasks): 66/72 task-level cells. Primary metric (grad-selective): 18/18 (3 tasks x 6 sizes). The 6 failures are math/code at 10-25% with mean_abs, downstream or engaged sets (beat random, not other tasks). Loss only; accuracy stage started 20:04. Match quality of controls at large sizes still to be reviewed.
- 2026-12-30 20:08: accuracy stage stopped at user's request, 0/73 saved; loss stage complete (601/601). Resume with run_all.sh.

### 2026-12-30, handoff review (HANDOFF.md)
Selective sets at level 0.25 are capped by eligibility (math 12.9%, code 13.9%, knowledge 22.1% of channels). Knowledge grad set at that level (+5.62) does not exceed the worst single random seed (+6.02): passes the coded seed-averaged rule, not the 'beyond the spread over seeds' wording in PROTOCOL.md (17/18 under that reading).
