# Experiment 001 protocol (fixed before main experiments; amendments of 2026-12-30 included)

Model Qwen/Qwen3-0.6B @ c1899de, FP32, RTX 2070. Unit = one gated MLP channel (28 layers x 3072).
A channel holds 3 x 1024 weights; all channels = 264,241,152 / 751,632,384 params (35.2%).
So 0.5/1/2/5/10/25 % of channels = 0.18/0.35/0.70/1.8/3.5/8.8 % of total params. Discovery is not compression.

## Data
calib: GSM8K train, MBPP train, TriviaQA validation slice (300 each). validation: MBPP validation (90).
eval: GSM8K test (200), MBPP test (200, format-matched to calib), TriviaQA validation disjoint slice (300),
HumanEval (164, external generalization only; a dataset difference is not evidence of neural specialization).
Instruction precedes content in every prompt (content activations can then depend on the task). Seed 0, deduplicated, no shared question (check.py).
Limits: the model may have seen any of these benchmarks in pretraining.

## Confound controls (amendment 1)
- copy_{math,code,knowledge}: identical content, "repeat this" instead of solving.
- fmt_numbers: digit-heavy text, no maths. fmt_codesyntax: code punctuation around trivia, no programming.
- Output style: style_knowledge_long, style_knowledge_code (templated responses), style_math_short.
- Prompt and response positions are recorded separately; chat-template tokens excluded; lengths stored per sample.
- A channel is called task-selective only if it beats the other tasks AND its own copy control AND the surface controls.
  Otherwise it is reported as format/content-selective.

## Importance
mean|a|, RMS, downstream contribution E||W_down[:,j] a_j|| = mean|a_j| * ||W_down[:,j]||, |a * dL/da| (gold response loss).
Note: downstream contribution is mean|a| times a per-channel constant. It reorders channels, but in a
task-vs-task ratio for one channel the constant cancels. It also ignores norms and later layers.

## Overlap (amendment 6)
Each task's set is chosen independently; sets may overlap. Report math/code/knowledge/shared (top in all three)/
context-dependent (selective on prompt or response positions only), with Jaccard between sets.

## Ablation
0.5, 1, 2, 5, 10, 25 %. Zero mask on the down_proj input.
Matched random: same count, same layer, same activation-magnitude decile (measured on pooled calib), excluding
the targeted channels, 5 seeds; report the fraction that could not be matched.

## Success criterion
For a task-selective set: drop on its own held-out task exceeds (a) the drop on other tasks and (b) the matched-random
drop on the same task, beyond the spread over seeds and a paired bootstrap 95 % CI over eval items.
No cartridge claim without this.

## Baseline gate (amendment 2)
Accuracy degradation is analysed only where the baseline leaves room to fall (proposed: >= 20 % and >= 40 correct
items). Tasks below that are reported with teacher-forced loss only.

## Out of scope here (amendment 7)
Attention heads and cross-layer circuits: later experiment.

## Statistics (refinements of 2026-12-30)
- Original, task-ablated and matched-random models run on identical items (ids checked, stats.py).
- Accuracy difference: paired bootstrap 95 % CI and exact McNemar. Teacher-forced loss difference with CI, alongside.
- Many task x level cells are tested: Holm correction within each task.
- Power: with 200-300 items, differences of a few points will often not be resolvable; report them as inconclusive.

## Importance metrics (empirical comparison, no default winner)
Spearman and top-k Jaccard between mean|a|, downstream and grad*act; then ablate each metric's top set at the same
levels and compare the measured effect on loss and accuracy.

## Matched-random quality (matched.py)
Report needed/matched/pool per layer and activation decile; shortfalls are flagged and filled from the nearest decile.
A flagged cell is not a clean matched control and is labelled as such.

## Order of work
instrumentation validation (validate.py) -> baseline -> collect incl. controls -> importance comparison -> ablation.

## Selection rules (fixed 2026-12-30, before any activation statistics existed; analyze.py)
- Response positions; each metric scaled by its layer mean. Primary metric: grad*act. mean|a| and downstream are secondary.
- Selective for task t: ranked by (M_t - max(other tasks, copy_t)) / M_t; eligible only if the margin is positive, M_t is above
  its layer median, and M_t exceeds both surface controls. Fewer eligible than requested is reported, not padded.
- Accuracy (generate) runs: primary selective sets + 3 matched seeds at all levels. Everything else: teacher-forced loss, 5 seeds.
- Style controls are reported (profile similarity), not used to filter.
- Caveat: gradient and response-position statistics use gold responses whose formats differ by task.

## Verdict rule (fixed 2026-12-30 before any ablation result; report.py)
Per task and level: own-task damage > matched-random (paired, per item, seeds averaged; 95 % CI > 0 and sign-flip p < 0.05 after
Holm within task) AND > damage on each other task (difference of independent bootstrap means, normal approximation, > 1.96 SE).
Holm family = all selective sets of a task across metrics, levels and eval sets. Accuracy claims also need the baseline gate.

## Change 1 (2026-12-30, after seeing activation overlap, before any ablation result)
selective_* sets require the task to exceed both others, so they are disjoint by construction; their 0 overlap is not a finding.
Added engaged_{task}: margin over its own copy control and above surface controls only, overlap allowed. Same matched-random
controls, same verdict rule, in the same Holm family. Loss stage only.

## Change 2 (2026-12-31, after all first-round results, before any gradient-matched ablation result): gradient-matched controls
- Random controls for selective_{t}_grad_x_act are matched per layer on the target task's response grad*act in 100 bins (matched_random, bins=100),
  same count, disjoint from the target; shortfalls filled from the nearest bin. Bin count chosen from matching quality only, no ablation results.
- Levels 0.5, 1, 2, 5 %. Loss: math, code, knowledge, 5 seeds. Accuracy: math and code, 3 seeds, levels 0.5 and 1 % (laptop, batch 8/4/8/4; selected sets and original rerun there).
- Verdict rule unchanged (report.py). Holm family = the selective sets of one task across these levels and eval sets.
- Outcomes: survives = claim task-specific channels; smaller but passing = report the smaller excess; fails = the selection score explains the effect.
- Code: gm.py. Results: results/ablation_{loss,generate}_gm/. Earlier results are not overwritten.
