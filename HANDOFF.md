# Neural Cartridge Lab, Experiment 001: research handoff (state at 2026-12-30)

Question: does Qwen3-0.6B have MLP channels specialised for math, code or factual knowledge, shown causally?

Evidence labels: **[M]** measured, in a raw file. **[P]** preliminary observation. **[H]** hypothesis. **[N]** not performed. **Unavailable** means not recorded.

## 0. Read this first
- **[M]** Teacher-forced loss stage complete (601/601). Accuracy stage complete (73/73, 2026-12-31): 9/18 task-level cells meet the criterion (math 5/6, code 4/6, knowledge gated out); see RESULTS.md and results/summary_generate.csv. The effects below in this file are changes in loss.
- **[M]** The pre-coded criterion passes in 66/72 task-level cells, 18/18 for the primary sets.
- **"25%" is not 25% for the selective sets.** Too few channels were eligible: math 11,067 (12.9%), code 11,946 (13.9%), knowledge 18,968 (22.1%). Earlier verbal summaries saying "every size up to 25%" overstated this.
- **Knowledge at its top level does not exceed the seed spread.** Its set costs +5.62; the worst single random seed costs +6.02. It passes the coded rule (seeds averaged, excess +1.41) but PROTOCOL.md also says "beyond the spread over seeds". Under that reading the primary result is 17/18. Decide which rule the paper uses and say so.
- **Random controls are matched on mean |activation|, not on the gradient score used to select.** See section 8.

## 1. Model and implementation
| Item | Value |
|---|---|
| Model | Qwen/Qwen3-0.6B, revision c1899de289a04d12100db370d81485cdf75e47ca |
| Layers / hidden / MLP intermediate | 28 / 1024 / 3072 |
| MLP | gated: down_proj(SiLU(gate_proj(x)) * up_proj(x)), no bias |
| Channel | one gate row, one up row, one down column (3 x 1024 = 3,072 weights) |
| Total channels | 86,016 |
| Parameters | 751,632,384 total; 264,241,152 MLP (35.2%) |
| Attention | 16 heads, q_proj output 2048; not studied |
| Precision | FP32 everywhere |
| Ablation | forward pre-hook on down_proj multiplies its input by a 0/1 mask |
| Note | config says tie_word_embeddings=True but the checkpoint holds both matrices; transformers leaves them untied |

**[M]** The down_proj pre-hook input equals SiLU(gate x) * up x bit for bit. **[M]** On one 10-token prompt, FP16 differed from FP32 by up to 0.158 in logits (argmax agreement 1.0), BF16 by 0.233 (0.9), hence FP32.

## 2. Data, prompts, metrics
| Split | HF dataset (config) | n | Source split |
|---|---|---|---|
| calib math | openai/gsm8k (main) | 300 | train |
| calib code | google-research-datasets/mbpp (full) | 300 | train |
| calib knowledge | mandarjoshi/trivia_qa (rc.nocontext) | 300 | validation |
| code_val | mbpp | 90 | validation (built, never used) |
| eval math | gsm8k | 200 | test |
| eval code | mbpp | 200 | test |
| eval code_humaneval | openai/openai_humaneval | 164 | test (external) |
| eval knowledge | trivia_qa | 300 | validation, disjoint from calib |

Seed 0, deduplicated on normalised content, no question shared between calibration and evaluation (check.py). The model may have seen these benchmarks in pretraining.

Prompts use the chat template with enable_thinking=False; the instruction always precedes the content.

| Task | Instruction | Gold response | Accuracy scorer | max_new_tokens |
|---|---|---|---|---|
| math | Solve step by step. End with 'Answer: <number>'. | GSM8K solution without <<>> + 'Answer: N' | last 'Answer: N', else last number | 512 |
| code | Complete this Python task. Reply with the full function in one ```python block. (MBPP adds 'It must pass: <first test>') | reference in a python block | MBPP asserts / HumanEval check, sandboxed with bwrap | 512 |
| knowledge | Answer with only the name or short phrase. | TriviaQA answer value | any alias appears in first line | 32 |

Control sets (calibration only, 300 each): copy_math, copy_code, copy_knowledge ("Repeat the following text exactly"); fmt_numbers (digits, no maths); fmt_codesyntax (code punctuation around trivia); style_knowledge_long, style_knowledge_code, style_math_short (same questions, other answer styles).

Metrics: per-item mean next-token cross-entropy over the gold response (truncated at 600 tokens); accuracy for generation.

### Baseline **[M]** (results/baseline.json)
| Set | Accuracy | Loss | Mean generated tokens | Peak VRAM GB | Batch |
|---|---|---|---|---|---|
| GSM8K | 0.625 | 1.521 | 235 | 4.06 | 8 |
| MBPP test | 0.265 | 1.920 | 83 | 4.89 | 4 |
| TriviaQA | 0.093 (28 correct) | 6.174 | 7 | 2.98 | 8 |
| HumanEval | 0.396 | 0.384 | 192 | 3.68 | 4 |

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
| Set | Rule | Overlap possible |
|---|---|---|
| selective_{t}_{metric} | rank by (M_t - max(other tasks, copy_t)) / M_t; margin > 0, M_t above layer median and above both fmt controls | no, disjoint by construction |
| engaged_{t} (grad only) | margin over copy_t only, same other filters | yes |
| highest_{t} | largest grad_x_act for task t | yes |
| lowest_{t} | smallest grad_x_act for t | yes |
| shared | largest minimum grad_x_act over the three tasks | - |
| lowest_global | smallest pooled mean|a| | - |

Primary metric grad_x_act (declared before statistics existed); mean_abs and downstream secondary. Style controls are reported, not used to filter. engaged_* was added after seeing activation overlap and before any ablation result (PROTOCOL.md, Change 1).

**[M]** Eligible selective channels (grad): math 11,067, code 11,946, knowledge 18,968. **[M]** At 5%, the last 7 layers hold 34% of the math set, 32% of code, 65% of knowledge. **[M]** Between metrics, mean_abs and downstream top sets agree (Jaccard 0.84-0.97); grad_x_act agrees with them much less (0.26-0.48); per-channel Spearman of grad vs mean_abs is -0.01 math, 0.33 code, 0.93 knowledge.

| Jaccard between tasks | Level | math~code | math~knowledge | code~knowledge | chance |
|---|---|---|---|---|---|
| highest importance | 1% | 0.204 | 0.119 | 0.105 | 0.005 |
| highest importance | 5% | 0.288 | 0.196 | 0.184 | 0.026 |
| engaged | 1% | 0.050 | 0.014 | 0.007 | 0.005 |
| engaged | 5% | 0.100 | 0.045 | 0.046 | 0.026 |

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
| Set | Level | Channels (actual %) | Eval | Loss increase [95% CI] | Random mean | Excess [95% CI] | Holm p |
|---|---|---|---|---|---|---|---|
| math | 0.5% | 430 (0.5%) | math | +0.516 [+0.487, +0.546] | +0.026 | +0.490 [+0.461, +0.520] | 0.0096 |
| math | 0.5% | 430 (0.5%) | code | +0.040 [+0.034, +0.045] | +0.045 | -0.005 [-0.012, +0.002] | 1.0000 |
| math | 0.5% | 430 (0.5%) | knowledge | -0.056 [-0.098, -0.012] | +0.180 | -0.235 [-0.288, -0.184] | 0.0096 |
| math | 0.5% | 430 (0.5%) | code_humaneval | +0.013 [+0.011, +0.015] | +0.010 | +0.003 [+0.000, +0.005] | 0.5071 |
| math | 1% | 860 (1.0%) | math | +0.696 [+0.660, +0.733] | -0.002 | +0.698 [+0.662, +0.736] | 0.0096 |
| math | 1% | 860 (1.0%) | code | +0.054 [+0.044, +0.064] | -0.006 | +0.060 [+0.048, +0.072] | 0.0096 |
| math | 1% | 860 (1.0%) | knowledge | -0.359 [-0.441, -0.282] | +0.164 | -0.523 [-0.616, -0.435] | 0.0096 |
| math | 1% | 860 (1.0%) | code_humaneval | +0.016 [+0.013, +0.019] | +0.005 | +0.011 [+0.007, +0.015] | 0.0096 |
| math | 2% | 1720 (2.0%) | math | +0.744 [+0.704, +0.784] | +0.020 | +0.724 [+0.684, +0.765] | 0.0096 |
| math | 2% | 1720 (2.0%) | code | +0.108 [+0.090, +0.128] | +0.055 | +0.053 [+0.033, +0.075] | 0.0096 |
| math | 2% | 1720 (2.0%) | knowledge | -0.303 [-0.383, -0.223] | +0.304 | -0.606 [-0.703, -0.510] | 0.0096 |
| math | 2% | 1720 (2.0%) | code_humaneval | +0.011 [+0.006, +0.015] | +0.023 | -0.013 [-0.017, -0.008] | 0.0096 |
| math | 5% | 4301 (5.0%) | math | +1.146 [+1.087, +1.206] | -0.004 | +1.150 [+1.093, +1.209] | 0.0096 |
| math | 5% | 4301 (5.0%) | code | +0.121 [+0.092, +0.152] | +0.145 | -0.023 [-0.062, +0.016] | 1.0000 |
| math | 5% | 4301 (5.0%) | knowledge | -0.330 [-0.436, -0.228] | +0.934 | -1.264 [-1.398, -1.136] | 0.0096 |
| math | 5% | 4301 (5.0%) | code_humaneval | +0.032 [+0.025, +0.038] | +0.027 | +0.005 [-0.002, +0.012] | 1.0000 |
| math | 10% | 8602 (10.0%) | math | +1.580 [+1.520, +1.641] | -0.119 | +1.699 [+1.637, +1.762] | 0.0096 |
| math | 10% | 8602 (10.0%) | code | +0.208 [+0.167, +0.252] | +0.483 | -0.275 [-0.341, -0.209] | 0.0096 |
| math | 10% | 8602 (10.0%) | knowledge | +0.981 [+0.804, +1.173] | +1.364 | -0.383 [-0.544, -0.213] | 0.0096 |
| math | 10% | 8602 (10.0%) | code_humaneval | +0.060 [+0.050, +0.070] | +0.057 | +0.003 [-0.008, +0.014] | 1.0000 |
| math | 25% | 11067 (12.9%) | math | +1.448 [+1.389, +1.507] | -0.084 | +1.532 [+1.473, +1.592] | 0.0096 |
| math | 25% | 11067 (12.9%) | code | +0.272 [+0.229, +0.317] | +0.160 | +0.113 [+0.064, +0.161] | 0.0096 |
| math | 25% | 11067 (12.9%) | knowledge | +0.839 [+0.634, +1.058] | +2.286 | -1.447 [-1.630, -1.253] | 0.0096 |
| math | 25% | 11067 (12.9%) | code_humaneval | +0.075 [+0.063, +0.087] | +0.092 | -0.018 [-0.031, -0.005] | 0.1140 |
| code | 0.5% | 430 (0.5%) | math | -0.006 [-0.009, -0.003] | +0.052 | -0.059 [-0.064, -0.053] | 0.0096 |
| code | 0.5% | 430 (0.5%) | code | +1.039 [+0.962, +1.117] | +0.047 | +0.992 [+0.914, +1.071] | 0.0096 |
| code | 0.5% | 430 (0.5%) | knowledge | +0.027 [+0.005, +0.049] | +0.286 | -0.259 [-0.306, -0.213] | 0.0096 |
| code | 0.5% | 430 (0.5%) | code_humaneval | +0.101 [+0.088, +0.114] | +0.012 | +0.088 [+0.076, +0.101] | 0.0096 |
| code | 1% | 860 (1.0%) | math | -0.009 [-0.013, -0.005] | -0.017 | +0.008 [+0.001, +0.016] | 0.4345 |
| code | 1% | 860 (1.0%) | code | +1.081 [+0.999, +1.161] | -0.033 | +1.114 [+1.036, +1.191] | 0.0096 |
| code | 1% | 860 (1.0%) | knowledge | +0.189 [+0.152, +0.227] | +0.206 | -0.017 [-0.070, +0.036] | 1.0000 |
| code | 1% | 860 (1.0%) | code_humaneval | +0.129 [+0.113, +0.146] | -0.004 | +0.134 [+0.117, +0.150] | 0.0096 |
| code | 2% | 1720 (2.0%) | math | +0.001 [-0.005, +0.008] | +0.051 | -0.050 [-0.060, -0.040] | 0.0096 |
| code | 2% | 1720 (2.0%) | code | +1.377 [+1.287, +1.467] | +0.059 | +1.318 [+1.232, +1.404] | 0.0096 |
| code | 2% | 1720 (2.0%) | knowledge | +0.066 [+0.009, +0.123] | +0.036 | +0.030 [-0.069, +0.129] | 1.0000 |
| code | 2% | 1720 (2.0%) | code_humaneval | +0.234 [+0.212, +0.257] | +0.013 | +0.221 [+0.198, +0.244] | 0.0096 |
| code | 5% | 4301 (5.0%) | math | -0.080 [-0.094, -0.067] | +0.054 | -0.134 [-0.150, -0.118] | 0.0096 |
| code | 5% | 4301 (5.0%) | code | +2.033 [+1.919, +2.145] | +0.176 | +1.857 [+1.745, +1.967] | 0.0096 |
| code | 5% | 4301 (5.0%) | knowledge | +0.777 [+0.642, +0.914] | +0.489 | +0.288 [+0.135, +0.442] | 0.0096 |
| code | 5% | 4301 (5.0%) | code_humaneval | +0.445 [+0.411, +0.480] | +0.062 | +0.383 [+0.350, +0.417] | 0.0096 |
| code | 10% | 8602 (10.0%) | math | -0.227 [-0.249, -0.204] | +0.110 | -0.337 [-0.358, -0.316] | 0.0096 |
| code | 10% | 8602 (10.0%) | code | +2.804 [+2.692, +2.915] | +0.227 | +2.577 [+2.470, +2.685] | 0.0096 |
| code | 10% | 8602 (10.0%) | knowledge | +1.945 [+1.716, +2.178] | +1.243 | +0.702 [+0.500, +0.902] | 0.0096 |
| code | 10% | 8602 (10.0%) | code_humaneval | +0.740 [+0.693, +0.787] | +0.050 | +0.690 [+0.643, +0.736] | 0.0096 |
| code | 25% | 11946 (13.9%) | math | -0.288 [-0.319, -0.259] | +0.272 | -0.561 [-0.589, -0.532] | 0.0096 |
| code | 25% | 11946 (13.9%) | code | +3.006 [+2.896, +3.116] | +0.696 | +2.310 [+2.199, +2.420] | 0.0096 |
| code | 25% | 11946 (13.9%) | knowledge | +2.494 [+2.203, +2.794] | +2.372 | +0.122 [-0.098, +0.345] | 1.0000 |
| code | 25% | 11946 (13.9%) | code_humaneval | +0.902 [+0.851, +0.953] | +0.368 | +0.534 [+0.482, +0.585] | 0.0096 |
| knowledge | 0.5% | 430 (0.5%) | math | -0.001 [-0.002, +0.000] | +0.030 | -0.031 [-0.036, -0.027] | 0.0096 |
| knowledge | 0.5% | 430 (0.5%) | code | -0.000 [-0.005, +0.004] | +0.083 | -0.083 [-0.092, -0.075] | 0.0096 |
| knowledge | 0.5% | 430 (0.5%) | knowledge | +2.045 [+1.783, +2.309] | +0.175 | +1.870 [+1.609, +2.133] | 0.0096 |
| knowledge | 0.5% | 430 (0.5%) | code_humaneval | +0.000 [-0.001, +0.001] | +0.016 | -0.015 [-0.017, -0.013] | 0.0096 |
| knowledge | 1% | 860 (1.0%) | math | -0.005 [-0.008, -0.003] | +0.050 | -0.055 [-0.061, -0.049] | 0.0096 |
| knowledge | 1% | 860 (1.0%) | code | -0.003 [-0.009, +0.004] | +0.053 | -0.056 [-0.066, -0.046] | 0.0096 |
| knowledge | 1% | 860 (1.0%) | knowledge | +2.629 [+2.347, +2.916] | +0.234 | +2.395 [+2.109, +2.684] | 0.0096 |
| knowledge | 1% | 860 (1.0%) | code_humaneval | -0.001 [-0.002, +0.000] | +0.015 | -0.017 [-0.019, -0.014] | 0.0096 |
| knowledge | 2% | 1720 (2.0%) | math | +0.021 [+0.016, +0.025] | +0.108 | -0.088 [-0.096, -0.079] | 0.0096 |
| knowledge | 2% | 1720 (2.0%) | code | +0.001 [-0.009, +0.012] | +0.146 | -0.145 [-0.158, -0.131] | 0.0096 |
| knowledge | 2% | 1720 (2.0%) | knowledge | +3.546 [+3.235, +3.865] | +0.379 | +3.166 [+2.857, +3.483] | 0.0096 |
| knowledge | 2% | 1720 (2.0%) | code_humaneval | -0.009 [-0.011, -0.006] | +0.026 | -0.035 [-0.039, -0.030] | 0.0096 |
| knowledge | 5% | 4301 (5.0%) | math | +0.066 [+0.054, +0.078] | +0.193 | -0.128 [-0.145, -0.111] | 0.0096 |
| knowledge | 5% | 4301 (5.0%) | code | +0.074 [+0.054, +0.094] | +0.258 | -0.184 [-0.208, -0.159] | 0.0096 |
| knowledge | 5% | 4301 (5.0%) | knowledge | +4.613 [+4.233, +4.992] | +0.408 | +4.205 [+3.844, +4.574] | 0.0096 |
| knowledge | 5% | 4301 (5.0%) | code_humaneval | -0.003 [-0.010, +0.004] | +0.085 | -0.088 [-0.097, -0.079] | 0.0096 |
| knowledge | 10% | 8602 (10.0%) | math | +0.089 [+0.067, +0.111] | +0.265 | -0.176 [-0.205, -0.148] | 0.0096 |
| knowledge | 10% | 8602 (10.0%) | code | +0.193 [+0.155, +0.231] | +0.406 | -0.213 [-0.255, -0.170] | 0.0096 |
| knowledge | 10% | 8602 (10.0%) | knowledge | +4.515 [+4.144, +4.875] | +0.522 | +3.993 [+3.670, +4.306] | 0.0096 |
| knowledge | 10% | 8602 (10.0%) | code_humaneval | +0.070 [+0.054, +0.088] | +0.138 | -0.067 [-0.086, -0.048] | 0.0096 |
| knowledge | 25% | 18968 (22.1%) | math | +0.336 [+0.284, +0.390] | +1.000 | -0.664 [-0.721, -0.606] | 0.0096 |
| knowledge | 25% | 18968 (22.1%) | code | +0.490 [+0.426, +0.554] | +1.909 | -1.419 [-1.500, -1.340] | 0.0096 |
| knowledge | 25% | 18968 (22.1%) | knowledge | +5.619 [+5.228, +6.001] | +4.213 | +1.406 [+0.998, +1.807] | 0.0096 |
| knowledge | 25% | 18968 (22.1%) | code_humaneval | +0.212 [+0.184, +0.242] | +0.818 | -0.606 [-0.646, -0.566] | 0.0096 |

Readings:
- **[M]** Each primary set raises its own task's loss more than matched random at every level.
- **[M]** Code channels also raise external HumanEval loss above random at every level (+0.10 to +0.90 on a base of 0.384).
- **[M]** Cross-task damage grows with size for the code set (knowledge +0.78 at 5%, +1.94 at 10%, +2.49 at its top level).
- **[M]** Some removals lower another task's loss (for example the code set on math).
- Effects are absolute nats on tasks with very different base losses; consider also reporting relative change.

### 7b. Other set families **[M]**, own-task loss increase
| Set family (own task, random in brackets) | Task | 0.5% | 1% | 2% | 5% | 10% | 25% |
|---|---|---|---|---|---|---|---|
| selective_{t}_mean_abs | math | +0.22 (+0.04) | +0.51 (-0.02) | +0.71 (-0.02) | +0.78 (-0.07) | +1.08 (-0.01) | +1.12 (-0.08) |
| selective_{t}_mean_abs | code | +0.65 (-0.01) | +0.96 (+0.05) | +1.44 (+0.25) | +1.99 (+0.16) | +2.79 (+0.18) | +3.34 (+0.06) |
| selective_{t}_mean_abs | knowledge | +2.01 (+0.11) | +2.34 (+0.16) | +2.64 (+0.13) | +3.64 (+0.51) | +5.15 (+1.51) | +4.92 (+3.89) |
| selective_{t}_downstream | math | +0.22 (+0.00) | +0.53 (-0.01) | +0.70 (+0.01) | +0.84 (-0.08) | +1.08 (-0.02) | +1.11 (-0.02) |
| selective_{t}_downstream | code | +0.66 (+0.02) | +0.93 (+0.04) | +1.43 (+0.10) | +2.03 (+0.11) | +2.77 (+0.08) | +3.45 (+0.30) |
| selective_{t}_downstream | knowledge | +2.00 (+0.12) | +2.25 (+0.13) | +2.59 (+0.24) | +3.81 (+0.57) | +5.07 (+0.66) | +5.02 (+2.47) |
| engaged_{t} | math | +0.42 (+0.01) | +0.64 (+0.05) | +0.77 (+0.06) | +1.05 (-0.02) | +1.44 (+0.14) | +1.56 (+0.37) |
| engaged_{t} | code | +0.95 (+0.05) | +0.99 (+0.02) | +1.06 (+0.04) | +1.54 (+0.02) | +2.29 (+0.29) | +3.82 (+0.44) |
| engaged_{t} | knowledge | +2.16 (+0.18) | +2.51 (+0.24) | +3.39 (+0.29) | +4.25 (+0.61) | +4.65 (+1.38) | +5.81 (+4.41) |
| highest_{t} | math | +0.70 (+0.04) | +1.40 (+0.02) | +3.13 (+0.08) | +8.19 (+0.15) | +8.49 (+0.29) | +9.17 (+0.21) |
| highest_{t} | code | +3.02 (+0.04) | +3.99 (+0.06) | +6.90 (+0.11) | +10.27 (+0.24) | +10.92 (+0.11) | +11.95 (+0.07) |
| highest_{t} | knowledge | +6.31 (+0.29) | +6.67 (+0.17) | +9.06 (-0.01) | +10.07 (+0.35) | +11.03 (+1.72) | +9.67 (+5.32) |
| lowest_{t} | math | -0.00 | -0.01 | -0.00 | +0.02 | +0.07 | -0.01 |
| lowest_{t} | code | -0.01 | -0.01 | -0.01 | -0.02 | -0.04 | -0.01 |
| lowest_{t} | knowledge | +0.01 | +0.16 | +0.20 | +0.08 | -0.03 | +0.53 |

| Set | Eval | 0.5% | 1% | 2% | 5% | 10% | 25% |
|---|---|---|---|---|---|---|---|
| shared | math | +0.65 | +1.94 | +3.36 | +7.27 | +10.61 | +8.80 |
| shared | code | +1.94 | +3.83 | +5.56 | +12.12 | +12.37 | +10.87 |
| shared | knowledge | +3.34 | +4.12 | +5.99 | +8.72 | +10.58 | +9.35 |
| lowest_global | math | -0.04 | -0.07 | -0.15 | -0.26 | -0.07 | +2.23 |
| lowest_global | code | +0.02 | +0.03 | -0.00 | -0.24 | +0.30 | +4.21 |
| lowest_global | knowledge | +0.30 | +0.07 | +0.33 | +4.49 | +4.31 | +3.34 |

**[M]** highest_* sets do far more damage than selective sets, and shared damages all tasks: large activity or gradient alone marks generally important channels. lowest_* sets are close to zero.

## 8. Random controls and matching quality
matched.py: same per-layer count, same within-layer decile of mean|a| pooled over the three calibration tasks, never overlapping the target, seeds 0-4. A shortfall in a decile is filled from the nearest decile and flagged; if over half a layer is targeted the control is left short (only shared at 25%, short by 56) and cannot count as success.

**[M]** Share of channels matched in the exact layer and decile (worst seed):

| Targeted set | 0.5% | 1% | 2% | 5% | 10% | 25% |
|---|---|---|---|---|---|---|
| selective_math_grad_x_act | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| selective_code_grad_x_act | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| selective_knowledge_grad_x_act | 100.0% | 100.0% | 100.0% | 100.0% | 99.7% | 98.3% |
| engaged_math | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| engaged_code | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| engaged_knowledge | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 96.8% |
| highest_math | 100.0% | 100.0% | 100.0% | 97.9% | 77.3% | 66.9% |
| highest_code | 100.0% | 100.0% | 100.0% | 97.5% | 77.7% | 70.9% |
| highest_knowledge | 100.0% | 100.0% | 100.0% | 90.9% | 80.5% | 76.0% |
| shared | 100.0% | 100.0% | 100.0% | 74.2% | 71.1% | 63.3% |

The primary sets are matched exactly except knowledge at 10% (99.7%) and 25% (98.3%). highest and shared controls are poor at large sizes. Per-layer, per-decile cells (seed 0) are in results/importance.json under "match".

Not controlled: gradient magnitude. **[H]** Part of the selective-vs-random gap may be because the sets were chosen for high gradient attribution; the cross-task comparison is what argues for task specificity.

## 9. Structured pruning (prune.py)
Drops the selected rows of gate_proj and up_proj and columns of down_proj per layer and updates in/out features; the checkpoint on disk is only read.

**[M]** CPU, FP32, 9 eval prompts, forward logits (results/prune_check.json):

| Mask | Channels | Params after | Smaller by | Max logit diff | Argmax agreement |
|---|---|---|---|---|---|
| selective_math_grad_x_act@0.005 | 430 | 750,311,424 | 0.176% | 1.0e-04 | 1.0 |
| selective_code_grad_x_act@0.05 | 4301 | 738,419,712 | 1.758% | 1.1e-04 | 1.0 |
| shared@0.25 | 21504 | 685,572,096 | 8.789% | 1.3e-04 | 1.0 |

**[N]** Generation equivalence, loss or accuracy of a saved pruned model, file size, latency, VRAM.

## 10. Size reduction (arithmetic: channels x 3,072)
| Level | Channels | Parameters removed | % of model | % of MLP |
|---|---|---|---|---|
| 0.5% | 430 | 1,320,960 | 0.18% | 0.50% |
| 1% | 860 | 2,641,920 | 0.35% | 1.00% |
| 2% | 1720 | 5,283,840 | 0.70% | 2.00% |
| 5% | 4301 | 13,212,672 | 1.76% | 5.00% |
| 10% | 8602 | 26,425,344 | 3.52% | 10.00% |
| 25% | 21504 | 66,060,288 | 8.79% | 25.00% |

For the sets actually selected at "25%": math 4.5%, code 4.9%, knowledge 7.8% of the model. Finding channels is not compression: removing a task's set damages that task, so it is not a way to shrink the model while keeping that skill.

## 11. Repository, commands, dependencies
Path: /mnt/storage/neural-cartridge-lab. GitHub (public): github.com/sarvadnya2030/task-neuron-ablation at e723a34, **which predates the final loss results**.

| File | Role |
|---|---|
| PROTOCOL.md / RESULTS.md / CLAUDE.md | design and rules / dated log incl. failures / recording rules |
| common.py | model loading, data splits, mask hooks, scorers, sandbox |
| evaluate.py | baseline; loss and generation routines |
| collect.py, analyze.py, matched.py | statistics, selection, controls |
| ablate.py | loss and generate stages, resumable |
| report.py, stats.py | paired statistics and verdicts |
| prune.py | slicing check |
| validate.py, check.py, test_report.py, bench*.py | instrumentation, leakage/sandbox, statistics and batching checks |
| manifest.py, results/manifests/ | versions, model and code hashes per launch |
| viz.py, story.py, story_all.py, try.py, handoff.py | explainer pages, interactive demo, this document |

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
| Item | Value |
|---|---|
| GPU | RTX 2070 laptop, 8 GB, driver 580.196.11 |
| CPU / RAM | i7-10875H / 31 GB |
| Peak VRAM | 2.98-4.89 GB in baseline; 5.31 GB worst-case batch 16 x 512 generation |
| VRAM reservation | common.load() holds all free VRAM so other programs cannot take it |
| Loss stage | 601 variants, median 43 s, 7.4 h summed |
| Activation collection | about 15 min |
| Generate stage | not timed; estimate 12-25 h |
| Temperature | 86-91 C observed, software thermal throttling active |
| A5000 (16 GB) | never used; unreachable when tried |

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
| # | Experiment | Question it answers | Cost |
|---|---|---|---|
| 1 | Run the already-specified generate stage | Does the loss damage change what the model actually gets right, and only for its own task? Pre-registered, so it is confirmatory. | 12-25 h on the 2070 |
| 2 | Format-swap evaluation of the existing masks: math answered as code or a bare number, code explained in prose, trivia answered at length | Are these skill channels or output-format channels? This is the biggest threat to the claim. | new eval items; loss only is cheap |
| 3 | Re-select on a second, independent calibration split and compare (Jaccard, and the damage from the new sets), adding controls matched on gradient magnitude | Are the channels a stable property of the model, or of these 300 questions and this selection score? | about 15 min collection plus a primary-set loss run |

Experiments 2 and 3 were designed after seeing results, so report them as exploratory unless their rules are written down before running them.
