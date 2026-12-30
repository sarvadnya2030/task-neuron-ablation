# task-neuron-ablation

**Do Small Language Models Have Task-Specific Neurons? Causal Ablation and Structured Pruning of MLP Channels in Qwen3-0.6B**

Switch off small parts of a language model and see which skills break.

**Question:** does Qwen3-0.6B have MLP channels specialised for math, code or factual knowledge, and can that be shown causally (not just from activations)?

**Method:** score channels on calibration data, zero them, and compare the damage on held-out examples with matched random channels. Then physically slice them out (structured pruning).

**Status (work in progress):** baseline done, ablation running, pruning code verified against masking. No accuracy results and no specialisation claim yet. See `RESULTS.md`.

- `PROTOCOL.md`: design and success rules, fixed before ablation results
- `run_all.sh`: evaluate, collect, analyze, ablate
- `report.py`: paired statistics and verdicts
- `prune.py`: slice channels, check sliced = masked

Activation dumps and model/dataset caches are not committed.
