"""Masked evaluation on identical eval items. One JSON per condition; re-running skips finished ones."""
import argparse, json, os, time, numpy as np, torch
import evaluate as ev_mod
from common import *
from evaluate import evaluate, tf_loss

def conditions(stage, levels=(0.005, 0.01, 0.02, 0.05, 0.10, 0.25)):
    out = ["original"]
    for l in levels:
        for t in TASKS:
            out += [f"selective_{t}_grad_x_act@{l}"] + [f"random_selective_{t}_grad_x_act_s{s}@{l}" for s in range(5 if stage == "loss" else 3)]
        if stage == "loss":
            for t in TASKS:
                out += [f"selective_{t}_mean_abs@{l}", f"selective_{t}_downstream@{l}", f"highest_{t}@{l}", f"lowest_{t}@{l}"]
                out += [f"random_highest_{t}_s{s}@{l}" for s in range(5)]
                out += [f"random_selective_{t}_{m}_s{s}@{l}" for m in ("mean_abs", "downstream") for s in range(5)]
            for t in TASKS:
                out += [f"engaged_{t}@{l}"] + [f"random_engaged_{t}_s{s}@{l}" for s in range(5)]
            out += [f"shared@{l}", f"lowest_global@{l}"] + [f"random_shared_s{s}@{l}" for s in range(5)]
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=("loss", "generate"))
    ap.add_argument("--levels", type=float, nargs="+", default=[0.005, 0.01, 0.02, 0.05, 0.10, 0.25])
    ap.add_argument("--laptop-batch", action="store_true", help="8/4/8/4, fits the 8 GB card")
    a = ap.parse_args()
    if a.laptop_batch: ev_mod.BATCH.update(math=8, code=4, knowledge=8, code_humaneval=4)
    _, ev = splits()
    masks = np.load(f"{ROOT}/results/masks.npz")
    model, tok = load()
    out = f"{ROOT}/results/ablation_{a.stage}"; os.makedirs(out, exist_ok=True)
    todo = conditions(a.stage, a.levels)
    for n, name in enumerate(todo):
        path = f"{out}/{name}.json"
        if os.path.exists(path): continue
        start = time.time()
        keep = torch.ones(model.config.num_hidden_layers, model.config.intermediate_size, dtype=torch.bool)
        if name != "original": keep = ~torch.from_numpy(masks[name])
        hooks = apply_mask(model, keep)
        res = {"condition": name, "ablated": int((~keep).sum()), "sets": {}}
        for t in EVAL_SETS:
            if a.stage == "loss":
                res["sets"][t] = {"per_item": [{"id": x["id"], "loss": l} for x, l in zip(ev[t], tf_loss(model, tok, ev[t]))]}
            else:
                res["sets"][t] = evaluate(model, tok, t, ev[t])
        for h in hooks: h.remove()
        res["seconds"] = time.time() - start
        json.dump(res, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
        print(f"{n + 1}/{len(todo)} {name} {res['seconds']:.0f}s", flush=True)
