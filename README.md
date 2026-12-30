# task-neuron-ablation

**Do Small Language Models Have Task-Specific Neurons? Causal Ablation and Structured Pruning of MLP Channels in Qwen3-0.6B**

Switch off small parts of a language model and see which skills break.

**Question:** does Qwen3-0.6B have MLP channels specialised for math, code or factual knowledge, and can that be shown causally (not just from activations)?

**Method:** score channels on calibration data, zero them, and compare the damage on held-out examples with matched random channels. Then physically slice them out (structured pruning).

**Status (work in progress):** baseline, channel selection and loss ablation (601 of 601 conditions) are done, and pruning is verified against masking on forward outputs. The accuracy stage and the pruning speed/memory/size benchmarks have not been run, so there is no accuracy claim. Loss results and their caveats are in `HANDOFF.md`.

- `PROTOCOL.md`: design and success rules, fixed before ablation results
- `run_all.sh`: evaluate, collect, analyze, ablate
- `report.py`: paired statistics and verdicts
- `prune.py`: slice channels, check sliced = masked

Activation dumps and model/dataset caches are not committed.

## Run the accuracy stage on another machine

Needs torch 2.5.1, transformers 5.3.0, datasets 4.6.0, numpy 2.2.6, `bwrap`, and `/usr/bin/python3.10` (used by the code sandbox). The model and datasets download on first run into `hf/`.

```bash
/usr/bin/python3 -u ablate.py generate   # resumes; skips finished conditions
```

Do not use `run_all.sh` there: it redoes channel selection from activation dumps that are not in the repo. `results/masks.npz` holds the channels already selected.

Dataset revisions are not pinned, so check the evaluation items match first:

```bash
/usr/bin/python3 -c "import json;from common import *;ev=splits()[1];o=json.load(open('results/ablation_loss/original.json'))['sets'];assert all([x['id'] for x in ev[t]]==[r['id'] for r in o[t]['per_item']] for t in EVAL_SETS);print('same items')"
```
