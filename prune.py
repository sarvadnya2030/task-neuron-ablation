"""Experiment E: physically remove channels, and check the sliced model equals the masked one (CPU).
python prune.py [mask_name ...]   -> results/prune_check.json. The original checkpoint is only read."""
import json, sys, numpy as np, torch
from torch import nn
from common import ROOT, load, apply_mask, chat_ids, splits

def prune(model, keep):
    """keep: bool [layers, channels]. In place: drop gate/up rows and down columns."""
    for k, layer in zip(keep, model.model.layers):
        m, idx = layer.mlp, k.nonzero().flatten()
        for name, dim in (("gate_proj", 0), ("up_proj", 0), ("down_proj", 1)):
            lin = getattr(m, name)
            lin.weight = nn.Parameter(lin.weight.index_select(dim, idx).clone(), requires_grad=False)
            lin.out_features, lin.in_features = lin.weight.shape

if __name__ == "__main__":
    torch.set_num_threads(4)  # the GPU ablation run needs the other cores
    names = sys.argv[1:] or ["selective_math_grad_x_act@0.005", "selective_code_grad_x_act@0.05", "shared@0.25"]
    masks = np.load(f"{ROOT}/results/masks.npz")
    model, tok = load(device="cpu")
    ev = splits()[1]
    prompts = [chat_ids(tok, x["prompt"]) for s in ("math", "code", "knowledge") for x in ev[s][:3]]
    logits = lambda: [model(torch.tensor([p])).logits[0] for p in prompts]
    total = sum(p.numel() for p in model.parameters())
    original = {n: p for n, p in model.named_parameters()}
    linears = [getattr(l.mlp, n) for l in model.model.layers for n in ("gate_proj", "up_proj", "down_proj")]
    weights = [(l, l.weight, l.in_features, l.out_features) for l in linears]
    out = []
    with torch.no_grad():
        for name in names:
            keep = ~torch.from_numpy(masks[name])
            hooks = apply_mask(model, keep)
            masked = logits()
            for h in hooks: h.remove()
            prune(model, keep)
            sliced = logits()
            params = sum(p.numel() for p in model.parameters())
            removed = int((~keep).sum())
            assert total - params == removed * 3 * model.config.hidden_size, "parameter count is off"
            r = {"mask": name, "channels_removed": removed, "params_before": total, "params_after": params,
                 "percent_smaller": 100 * (total - params) / total,
                 "max_logit_diff": max(float((a - b).abs().max()) for a, b in zip(masked, sliced)),
                 "argmax_agreement": float(torch.cat([a.argmax(-1) == b.argmax(-1) for a, b in zip(masked, sliced)]).float().mean())}
            print(r, flush=True)
            out.append(r)
            for lin, w, i, o in weights:  # restore for the next mask
                lin.weight, lin.in_features, lin.out_features = w, i, o
    json.dump(out, open(f"{ROOT}/results/prune_check.json", "w"), indent=1)
    assert all(r["argmax_agreement"] == 1.0 and r["max_logit_diff"] < 1e-2 for r in out), "sliced != masked"
    print("PASS")
