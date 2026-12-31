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

## 2026-12-30: accuracy stage started on a second machine
- Machine: ZBook, RTX A5000 Laptop 16 GB, driver 580.196.07; torch 2.5.1+cu124, transformers 5.3.0, datasets 5.0.1, numpy 2.2.6 (laptop had cu121 and datasets 4.6.0). Code at e3eb18f, ~/task-neuron-ablation.
- Cross-machine check (original model): evaluation item ids identical for all four sets; per-item loss vs laptop, mean / max abs diff: math 1.34e-6 / 4.89e-6, code 1.22e-6 / 5.25e-6, knowledge 8.06e-6 / 7.06e-5, HumanEval 4.22e-7 / 3.52e-6. Sandbox pass/fail test correct.
- Run: `ablate.py generate`, 73 conditions, started about 23:54. Log results/generate.log, GPU samples every 60 s in results/gpu_generate.csv (both on the ZBook). First samples: 68-69 C, 80 W, 96-99 % use.

### Accuracy stage restarted with a larger batch (0 conditions had finished)
- Benchmark on the A5000, unmasked model, 128 new tokens, tokens/s (peak GB). math: bs16 428 (3.8), bs32 514 (4.7), bs64 481 (7.2), bs128 501 (11.6). code: bs16 405 (3.8), bs32 481 (4.8), bs64 524 (6.8), bs128 out of memory. Outputs of the first 32 items were identical to bs16 at every size that ran.
- GPU is at its 80 W software power cap (reported max 85 W), nvidia-powerd inactive.
- Change: generation batch 16/16/16/8 -> 32/32/32/16; scoring runs in 8 threads. Every condition in this run, including "original", uses these settings. Laptop baseline.json used 8/4/8/4 (math, code, knowledge, HumanEval).
- Batch 32 crashed (CUDA out of memory) on the code set, batch at items 64-95: item 87 has a 1,759-token prompt (median 71) and padding the batch to it does not fit. The 128-token benchmark did not cover this. Fix: batches with a prompt over 800 tokens are generated in groups of 8 (depends only on the inputs, so identical in every condition). No condition had finished.
- nvidia-powerd enabled on the ZBook by the user: power limit 80 -> 85 W (the daemon logs that full Dynamic Boost is unsupported).
- Correction: the laptop split above was stopped by the user within about two minutes; no laptop condition finished. The whole accuracy stage stays on the A5000.
- 2026-12-31: accuracy stage split across two machines. Laptop (RTX 2070 8 GB) runs "original" plus both largest levels (0.25 and 0.10, 25 conditions) at batch 16/16/16/8; the A5000 runs the rest at 32/32/32/16. Each level stays on one machine so selective vs random is same-hardware; laptop JSONs are copied to the A5000 so it skips them. ablate.py gained --levels and --half-batch.
- 2026-12-31 01:10 laptop share of accuracy run started (25% then 10%, batch 8/4/8/4) after user's go.
- 2026-12-31 01:40: laptop "original" took 1856 s (ZBook 858 s) and matches the laptop baseline accuracy on all four sets (0.625 / 0.265 / 0.093 / 0.396), as does the ZBook's. Laptop share now projected to end about 14:00, not midday. Merge rule: take a level from one machine only (laptop's if all 12 of its conditions finished, else the ZBook's).

### Progress 2026-12-31 08:06 (partial, no statistics yet)
- ZBook 32 conditions, laptop 8. Laptop conditions at 25% take about 52 min each, so it now stops after the 25% size (stop_after_25.sh) and the ZBook does 10%.
- Own-task accuracy, selected vs mean of 3 random draws. 0.5%: math 13.5 vs 55.2; MBPP 1.5 vs 23.7 (HumanEval 5.5 vs 38.0); knowledge 10.0 vs 10.1. 1%: math 4.5 vs 51.0; MBPP 0.0 vs 24.2; knowledge 10.3 vs 8.9.
- Knowledge shows no accuracy effect at 0.5% or 1% despite the loss increase. At 25% nearly everything is destroyed for selected and random alike.
- 2026-12-31: hardware naming: the 'laptop' (RTX 2070 8 GB) is an MSI; the A5000 machine is the ZBook. Target venue under consideration: NAACL 2027 SRW (direct deadline 2027-01-11, AoE).
- 2026-12-31 11:12: MSI thermal guard stopped its run (above 87 C for 5 min) with 10 of 12 conditions at 25% done.
- 2026-12-31 12:27 MSI resumed for the last 2 conditions at 25% (run1 logs kept as *_run1.*).
- 2026-12-31 12:43 MSI run paused (SIGSTOP) at user request; the 'seconds' value of the interrupted condition will include the pause.
- 2026-12-31 12:43 MSI run stopped to free its GPU for the user; 10 of 12 conditions at 25% saved, so the ZBook will do the whole 25% level.
- 2026-12-31 12:59 MSI resumed for the last 2 conditions at 25%.
- 2026-12-31 12:56 MSI resumed again, so it finishes the 25% level (the 12:43 note about the ZBook doing all of it no longer applies). Full state: STATE.md.

## 2026-12-31: accuracy stage complete (73/73)
- Merge: 0.5-10% and `original` from the ZBook (A5000), 25% from the laptop (RTX 2070). Both `original` runs agree on every item on all four sets. Raw: results/zbook/, results/ablation_generate_msi/, merged results/ablation_generate/.
- Criterion (beats 3-seed matched random with Holm p<0.05 and beats both other tasks): 9/18. Math 5/6 (0.5-10%; 25% does not beat random after Holm). Code 4/6 (0.5-5%; 10% and 25% do not beat the other tasks). Knowledge gated out (baseline 9.3%).
- Full table: results/summary_generate.csv; verdicts: results/verdicts_generate.json.

## 2026-12-31 17:38: gradient-matched controls, loss (PROTOCOL.md Change 2)
- 60 control conditions, 5 seeds, levels 0.5-5%, all channels matched. 11/12 cells pass; code at 5% fails (selected +2.03 vs matched random +1.94).
- Own-task loss increase, selected / matched random at 0.5%: math +0.516 / +0.004, code +1.039 / +0.284, knowledge +2.045 / +0.084.
- Files: results/summary_loss_gm.csv, results/verdicts_loss_gm.json. The MSI paused several times for heat (results/gm.log). Accuracy at 0.5/1% running.

## 2026-12-31 19:35: progress note
- Matched-control accuracy run (0.5/1%, 17 conditions) paused with 3 finished. No accuracy conclusion yet.
- Gradient-matched loss result (11/12 cells pass) is complete; see the 17:38 entry and PROTOCOL.md Change 2.
- Next: finish the accuracy run, then a second model (Gemma 3 1B) and a format test.
