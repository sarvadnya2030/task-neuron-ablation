"""Builds HANDOFF.md; numeric tables come straight from result files. python handoff.py"""
import csv, json
from common import ROOT
rows = list(csv.DictReader(open(f"{ROOT}/results/summary_loss.csv")))
I = json.load(open(f"{ROOT}/results/importance.json"))
g = {(r["set"], float(r["level"]), r["eval"]): r for r in rows}
L = [0.005, 0.01, 0.02, 0.05, 0.1, 0.25]; T = ["math", "code", "knowledge"]
pc = lambda l: f"{l*100:g}%"
def table(head, body): return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in body])
prim = lambda t, l, s: g[(f"selective_{t}_grad_x_act", l, s)]
f = lambda r, k: float(r[k])
main = table(["Set", "Level", "Channels (actual %)", "Eval", "Loss increase [95% CI]", "Random mean", "Excess [95% CI]", "Holm p"],
    [[t, pc(l), f"{prim(t,l,s)['ablated']} ({int(prim(t,l,s)['ablated'])/860.16:.1f}%)", s,
      f"{f(prim(t,l,s),'damage'):+.3f} [{f(prim(t,l,s),'damage_lo'):+.3f}, {f(prim(t,l,s),'damage_hi'):+.3f}]", f"{f(prim(t,l,s),'random_damage'):+.3f}",
      f"{f(prim(t,l,s),'excess'):+.3f} [{f(prim(t,l,s),'excess_lo'):+.3f}, {f(prim(t,l,s),'excess_hi'):+.3f}]", f"{float(prim(t,l,s)['p_holm']):.4f}"]
     for t in T for l in L for s in T + ["code_humaneval"]])
def own(kind, t, l):
    r = g[(kind, l, t)]; return f"{f(r,'damage'):+.2f}" + (f" ({f(r,'random_damage'):+.2f})" if r.get("random_damage") else "")
others = table(["Set family (own task, random in brackets)", "Task"] + [pc(l) for l in L],
    [[k.replace("%s", "{t}"), t] + [own(k % t, t, l) for l in L] for k in ("selective_%s_mean_abs", "selective_%s_downstream", "engaged_%s", "highest_%s", "lowest_%s") for t in T])
shared = table(["Set", "Eval"] + [pc(l) for l in L], [[n, s] + [f"{f(g[(n,l,s)],'damage'):+.2f}" for l in L] for n in ("shared", "lowest_global") for s in T])
def match(name, l):
    ms = [I["match"][f"{name}@{l}/s{s}"] for s in range(5)]; n = I["sets"][f"{name}@{l}"]["selected"]
    return f"{min(m['matched']/m['needed'] for m in ms)*100:.1f}%" + (f" (short {ms[0]['needed']-ms[0]['matched']})" if ms[0]["needed"] < n else "")
matching = table(["Targeted set"] + [pc(l) for l in L], [[n] + [match(n, l) for l in L] for n in
    [f"selective_{t}_grad_x_act" for t in T] + [f"engaged_{t}" for t in T] + [f"highest_{t}" for t in T] + ["shared"]])
size = table(["Level", "Channels", "Parameters removed", "% of model", "% of MLP"],
    [[pc(l), round(l*86016), f"{round(l*86016)*3072:,}", f"{round(l*86016)*3072/751632384*100:.2f}%", f"{round(l*86016)/860.16:.2f}%"] for l in L])
prune = table(["Mask", "Channels", "Params after", "Smaller by", "Max logit diff", "Argmax agreement"],
    [[r["mask"], r["channels_removed"], f"{r['params_after']:,}", f"{r['percent_smaller']:.3f}%", f"{r['max_logit_diff']:.1e}", r["argmax_agreement"]] for r in json.load(open(f"{ROOT}/results/prune_check.json"))])
jac = table(["Jaccard between tasks", "Level", "math~code", "math~knowledge", "code~knowledge", "chance"],
    [[n, pc(float(l))] + [f"{v:.3f}" for v in I["metric_agreement"][l][k].values()] + [f"{I['metric_agreement'][l]['chance_jaccard']:.3f}"]
     for k, n in (("jaccard_between_tasks_top_importance", "highest importance"), ("jaccard_between_tasks_engaged", "engaged")) for l in ("0.01", "0.05")])

doc = f"""# Neural Cartridge Lab, Experiment 001: research handoff (state at 2026-12-30)

Question: does Qwen3-0.6B have MLP channels specialised for math, code or factual knowledge, shown causally?

Evidence labels: **[M]** measured, in a raw file. **[P]** preliminary observation. **[H]** hypothesis. **[N]** not performed. **Unavailable** means not recorded.

## 0. Read this first
- **[M]** Teacher-forced loss stage complete (601/601). Accuracy stage complete (73/73, 2026-12-31): 9/18 task-level cells meet the criterion (math 5/6, code 4/6, knowledge gated out); see RESULTS.md and results/summary_generate.csv. The effects below in this file are changes in loss.
- **[M]** The pre-coded criterion passes in 66/72 task-level cells, 18/18 for the primary sets.
- **"25%" is not 25% for the selective sets.** Too few channels were eligible: math 11,067 (12.9%), code 11,946 (13.9%), knowledge 18,968 (22.1%). Earlier verbal summaries saying "every size up to 25%" overstated this.
- **Knowledge at its top level does not exceed the seed spread.** Its set costs +5.62; the worst single random seed costs +6.02. It passes the coded rule (seeds averaged, excess +1.41) but PROTOCOL.md also says "beyond the spread over seeds". Under that reading the primary result is 17/18. Decide which rule the paper uses and say so.
- **Random controls are matched on mean |activation|, not on the gradient score used to select.** See section 8.

## 1. Model and implementation
{table(["Item", "Value"], [["Model", "Qwen/Qwen3-0.6B, revision c1899de289a04d12100db370d81485cdf75e47ca"], ["Layers / hidden / MLP intermediate", "28 / 1024 / 3072"], ["MLP", "gated: down_proj(SiLU(gate_proj(x)) * up_proj(x)), no bias"], ["Channel", "one gate row, one up row, one down column (3 x 1024 = 3,072 weights)"], ["Total channels", "86,016"], ["Parameters", "751,632,384 total; 264,241,152 MLP (35.2%)"], ["Attention", "16 heads, q_proj output 2048; not studied"], ["Precision", "FP32 everywhere"], ["Ablation", "forward pre-hook on down_proj multiplies its input by a 0/1 mask"], ["Note", "config says tie_word_embeddings=True but the checkpoint holds both matrices; transformers leaves them untied"]])}

**[M]** The down_proj pre-hook input equals SiLU(gate x) * up x bit for bit. **[M]** On one 10-token prompt, FP16 differed from FP32 by up to 0.158 in logits (argmax agreement 1.0), BF16 by 0.233 (0.9), hence FP32.

## 2. Data, prompts, metrics
{table(["Split", "HF dataset (config)", "n", "Source split"], [["calib math", "openai/gsm8k (main)", 300, "train"], ["calib code", "google-research-datasets/mbpp (full)", 300, "train"], ["calib knowledge", "mandarjoshi/trivia_qa (rc.nocontext)", 300, "validation"], ["code_val", "mbpp", 90, "validation (built, never used)"], ["eval math", "gsm8k", 200, "test"], ["eval code", "mbpp", 200, "test"], ["eval code_humaneval", "openai/openai_humaneval", 164, "test (external)"], ["eval knowledge", "trivia_qa", 300, "validation, disjoint from calib"]])}

Seed 0, deduplicated on normalised content, no question shared between calibration and evaluation (check.py). The model may have seen these benchmarks in pretraining.

Prompts use the chat template with enable_thinking=False; the instruction always precedes the content.

{table(["Task", "Instruction", "Gold response", "Accuracy scorer", "max_new_tokens"], [["math", "Solve step by step. End with 'Answer: <number>'.", "GSM8K solution without <<>> + 'Answer: N'", "last 'Answer: N', else last number", 512], ["code", "Complete this Python task. Reply with the full function in one ```python block. (MBPP adds 'It must pass: <first test>')", "reference in a python block", "MBPP asserts / HumanEval check, sandboxed with bwrap", 512], ["knowledge", "Answer with only the name or short phrase.", "TriviaQA answer value", "any alias appears in first line", 32]])}

Control sets (calibration only, 300 each): copy_math, copy_code, copy_knowledge ("Repeat the following text exactly"); fmt_numbers (digits, no maths); fmt_codesyntax (code punctuation around trivia); style_knowledge_long, style_knowledge_code, style_math_short (same questions, other answer styles).

Metrics: per-item mean next-token cross-entropy over the gold response (truncated at 600 tokens); accuracy for generation.

### Baseline **[M]** (results/baseline.json)
{table(["Set", "Accuracy", "Loss", "Mean generated tokens", "Peak VRAM GB", "Batch"], [["GSM8K", "0.625", "1.521", 235, 4.06, 8], ["MBPP test", "0.265", "1.920", 83, 4.89, 4], ["TriviaQA", "0.093 (28 correct)", "6.174", 7, 2.98, 8], ["HumanEval", "0.396", "0.384", 192, 3.68, 4]])}

TriviaQA is below the accuracy gate (at least 20% and 40 correct), so it is reported by loss only. HumanEval's gold response repeats the prompt, so its loss is not comparable with other sets. Latency in this file is not publication grade (other processes held GPU memory for part of the run).

## 3. Activation collection and importance (collect.py)
- Input: prompt + gold response, one item at a time. Hooked tensor: down_proj input, all 28 x 3072 channels.
- Positions kept separately: prompt **content** tokens (instruction and template excluded) and response tokens.
- Stored per position type: mean|a|, RMS, fraction positive, downstream = mean|a_j| * ||W_down[:,j]||, per-sample mean|a| (float16), lengths. Response only: grad_x_act = mean |a * dL/da|, L = gold response cross-entropy.
- **[M]** Checked on CPU against brute force; gradient autograd -0.018926 vs finite difference -0.018888 (one item).
- Selection uses **response positions only**, each metric divided by its layer mean.
- **[N]** RMS, fraction-positive, prompt-position and per-sample statistics were collected but not analysed. The "context-dependent" category in PROTOCOL.md was not implemented.
- The downstream score is mean|a| times a per-channel constant, so the constant cancels in per-channel task ratios. It ignores norms and later layers.

## 4. Channel selection (analyze.py)
{table(["Set", "Rule", "Overlap possible"], [["selective_{t}_{metric}", "rank by (M_t - max(other tasks, copy_t)) / M_t; margin > 0, M_t above layer median and above both fmt controls", "no, disjoint by construction"], ["engaged_{t} (grad only)", "margin over copy_t only, same other filters", "yes"], ["highest_{t}", "largest grad_x_act for task t", "yes"], ["lowest_{t}", "smallest grad_x_act for t", "yes"], ["shared", "largest minimum grad_x_act over the three tasks", "-"], ["lowest_global", "smallest pooled mean|a|", "-"]])}

Primary metric grad_x_act (declared before statistics existed); mean_abs and downstream secondary. Style controls are reported, not used to filter. engaged_* was added after seeing activation overlap and before any ablation result (PROTOCOL.md, Change 1).

**[M]** Eligible selective channels (grad): math 11,067, code 11,946, knowledge 18,968. **[M]** At 5%, the last 7 layers hold 34% of the math set, 32% of code, 65% of knowledge. **[M]** Between metrics, mean_abs and downstream top sets agree (Jaccard 0.84-0.97); grad_x_act agrees with them much less (0.26-0.48); per-channel Spearman of grad vs mean_abs is -0.01 math, 0.33 code, 0.93 knowledge.

{jac}

Zero overlap among selective sets is a construction artefact, not a finding. **[M]** Response-position mean|a| profiles are very similar across everything (cosine about 0.8-0.94; code vs style_knowledge_code 0.94, code vs copy_code 0.93).

## 5. Levels and pass criterion
Levels: 0.5, 1, 2, 5, 10, 25% of 86,016. Rule in report.py, fixed before any ablation result, per task and level:
1. Own-task loss increase exceeds matched random (paired per item, 5 seeds averaged): bootstrap 95% CI > 0 (10,000 resamples) **and** sign-flip p < 0.05 after Holm within task (all selective and engaged sets, all levels, all eval sets).
2. Own-task increase exceeds each other task's increase (independent bootstrap, normal approximation, > 1.96 SE).
3. Control must have the same channel count. Accuracy claims also require the baseline gate.

The smallest p the test can return is 1/10,001; after Holm this appears as 0.0096.

## 6. The 601 variants (ablate.py loss)
One original plus 100 per level: per task, selective grad / mean_abs / downstream (each + 5 random), highest (+5), lowest (no random), engaged (+5); plus shared (+5) and lowest_global. Each variant is scored on all 864 eval items. One JSON per variant in results/ablation_loss/, per-item losses inside. 72 verdict cells = 3 tasks x 6 levels x 4 set types (grad, mean_abs, downstream, engaged).

The six failures **[M]** all beat random but not the other tasks: math mean_abs 10% and 25%, math downstream 25%, engaged math 25%, code downstream 25%, engaged code 25%.

## 7. Loss results

### 7a. Primary sets **[M]** (results/summary_loss.csv)
{main}

Readings:
- **[M]** Each primary set raises its own task's loss more than matched random at every level.
- **[M]** Code channels also raise external HumanEval loss above random at every level (+0.10 to +0.90 on a base of 0.384).
- **[M]** Cross-task damage grows with size for the code set (knowledge +0.78 at 5%, +1.94 at 10%, +2.49 at its top level).
- **[M]** Some removals lower another task's loss (for example the code set on math).
- Effects are absolute nats on tasks with very different base losses; consider also reporting relative change.

### 7b. Other set families **[M]**, own-task loss increase
{others}

{shared}

**[M]** highest_* sets do far more damage than selective sets, and shared damages all tasks: large activity or gradient alone marks generally important channels. lowest_* sets are close to zero.

## 8. Random controls and matching quality
matched.py: same per-layer count, same within-layer decile of mean|a| pooled over the three calibration tasks, never overlapping the target, seeds 0-4. A shortfall in a decile is filled from the nearest decile and flagged; if over half a layer is targeted the control is left short (only shared at 25%, short by 56) and cannot count as success.

**[M]** Share of channels matched in the exact layer and decile (worst seed):

{matching}

The primary sets are matched exactly except knowledge at 10% (99.7%) and 25% (98.3%). highest and shared controls are poor at large sizes. Per-layer, per-decile cells (seed 0) are in results/importance.json under "match".

Not controlled: gradient magnitude. **[H]** Part of the selective-vs-random gap may be because the sets were chosen for high gradient attribution; the cross-task comparison is what argues for task specificity.

## 9. Structured pruning (prune.py)
Drops the selected rows of gate_proj and up_proj and columns of down_proj per layer and updates in/out features; the checkpoint on disk is only read.

**[M]** CPU, FP32, 9 eval prompts, forward logits (results/prune_check.json):

{prune}

**[N]** Generation equivalence, loss or accuracy of a saved pruned model, file size, latency, VRAM.

## 10. Size reduction (arithmetic: channels x 3,072)
{size}

For the sets actually selected at "25%": math 4.5%, code 4.9%, knowledge 7.8% of the model. Finding channels is not compression: removing a task's set damages that task, so it is not a way to shrink the model while keeping that skill.

## 11. Repository, commands, dependencies
Path: /mnt/storage/neural-cartridge-lab. GitHub (public): github.com/sarvadnya2030/task-neuron-ablation at e723a34, **which predates the final loss results**.

{table(["File", "Role"], [["PROTOCOL.md / RESULTS.md / CLAUDE.md", "design and rules / dated log incl. failures / recording rules"], ["common.py", "model loading, data splits, mask hooks, scorers, sandbox"], ["evaluate.py", "baseline; loss and generation routines"], ["collect.py, analyze.py, matched.py", "statistics, selection, controls"], ["ablate.py", "loss and generate stages, resumable"], ["report.py, stats.py", "paired statistics and verdicts"], ["prune.py", "slicing check"], ["validate.py, check.py, test_report.py, bench*.py", "instrumentation, leakage/sandbox, statistics and batching checks"], ["manifest.py, results/manifests/", "versions, model and code hashes per launch"], ["viz.py, story.py, story_all.py, try.py, handoff.py", "explainer pages, interactive demo, this document"]])}

```
export HF_HOME=$PWD/hf
bash run_all.sh                                  # resumes; next step is the generate stage
/usr/bin/python3 report.py loss                  # or generate
/usr/bin/python3 validate.py; /usr/bin/python3 check.py
/usr/bin/python3 prune.py
```
Python 3.10.12, torch 2.5.1+cu121, transformers 5.3.0, datasets 4.6.0, numpy 2.2.6, tokenizers 0.22.2, huggingface_hub 1.33.0, matplotlib, bubblewrap. **Unavailable:** no requirements file or lock file.

**Not in git** (copy from the machine): results/ablation_loss/, results/activations/, results/masks.npz (sha256 starts c5b073bb), summary_loss.csv, gpu_baseline.csv, pipeline.log, results/discarded/, model and dataset cache in hf/. masks.npz is regenerated by analyze.py on every run_all.sh launch from fixed seeds; after the last relaunch importance.json was unchanged. Some conditions were computed before that relaunch.

## 12. Hardware, memory, runtime
{table(["Item", "Value"], [["GPU", "RTX 2070 laptop, 8 GB, driver 580.196.11"], ["CPU / RAM", "i7-10875H / 31 GB"], ["Peak VRAM", "2.98-4.89 GB in baseline; 5.31 GB worst-case batch 16 x 512 generation"], ["VRAM reservation", "common.load() holds all free VRAM so other programs cannot take it"], ["Loss stage", "601 variants, median 43 s, 7.4 h summed"], ["Activation collection", "about 15 min"], ["Generate stage", "not timed; estimate 12-25 h"], ["Temperature", "86-91 C observed, software thermal throttling active"], ["A5000 (16 GB)", "never used; unreachable when tried"]])}

## 13. Remaining work **[N]**
- Generate stage: original, primary selective sets and 3 random seeds at all levels (73 variants); then report.py generate (paired bootstrap, McNemar). Compare its own `original` with baseline.json: generation batch size changed from 8/4 to 16/8.
- Pruning benchmarks on an idle GPU: size on disk, latency, VRAM, quality.
- Re-measure baseline latency in a clean pass.
- Analyses of RMS, prompt positions and per-sample data; overlap heatmaps.
- Technical report. Replication on a second GPU or model.
- Cartridge prototype: only if the accuracy evidence supports specialisation.

## 14. Limitations, confounders, open questions
1. No behavioural (accuracy) evidence yet.
2. Format confound: the gradient uses gold responses whose style differs by task. Copy and fmt controls only partly address this; style controls do not filter.
3. Knowledge responses are very short (median 3 tokens, against 85 for math and 48 for code), and the model answers only 9% correctly, so "knowledge channels" may reflect answer format or confidence rather than stored facts.
4. Controls not matched on gradient magnitude.
5. One model, one calibration split, one data seed. Stability of the selected sets is unknown.
6. Zero ablation only; no mean ablation. Shifting activations off-distribution can inflate damage.
7. MLP channels only; attention and cross-layer circuits untouched.
8. Accuracy differences of a few points will often be unresolvable with 200-300 items.
9. Benchmark contamination is possible.
10. Open: are these skill channels, format channels, or vocabulary/output-distribution channels **[H]**?

## Next three experiments
{table(["#", "Experiment", "Question it answers", "Cost"], [["1", "Run the already-specified generate stage", "Does the loss damage change what the model actually gets right, and only for its own task? Pre-registered, so it is confirmatory.", "12-25 h on the 2070"], ["2", "Format-swap evaluation of the existing masks: math answered as code or a bare number, code explained in prose, trivia answered at length", "Are these skill channels or output-format channels? This is the biggest threat to the claim.", "new eval items; loss only is cheap"], ["3", "Re-select on a second, independent calibration split and compare (Jaccard, and the damage from the new sets), adding controls matched on gradient magnitude", "Are the channels a stable property of the model, or of these 300 questions and this selection score?", "about 15 min collection plus a primary-set loss run"]])}

Experiments 2 and 3 were designed after seeing results, so report them as exploratory unless their rules are written down before running them.
"""
open(f"{ROOT}/HANDOFF.md", "w").write(doc)
print(len(doc.splitlines()), "lines")
