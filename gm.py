"""Gradient-matched random controls (PROTOCOL.md, Change 2). python gm.py masks|loss|generate|report STAGE. Resumable."""
import json, os, shutil, sys, time, glob, numpy as np
from common import ROOT, TASKS, EVAL_SETS
from matched import matched_random

LEVELS = (0.005, 0.01, 0.02, 0.05)
R = f"{ROOT}/results"

def masks():
    M = np.load(f"{R}/masks.npz"); out = {}
    for t in TASKS:
        g = np.load(f"{R}/activations/{t}.npz")["response_grad_x_act"].astype(float)
        for l in LEVELS:
            s = M[f"selective_{t}_grad_x_act@{l}"]
            for k in range(5):
                m = matched_random(s, g, k, bins=100)[0]
                assert m.sum() == s.sum() and not (m & s).any()
                out[f"random_selective_{t}_grad_x_act_s{k}@{l}"] = m
    np.savez_compressed(f"{R}/masks_gm.npz", **out); print(len(out), "masks")

def todo(stage):
    if stage == "loss":
        return [f"random_selective_{t}_grad_x_act_s{k}@{l}" for l in LEVELS for t in TASKS for k in range(5)]
    return ["original"] + [n for l in LEVELS[:2] for t in ("math", "code")
                           for n in [f"selective_{t}_grad_x_act@{l}"] + [f"random_selective_{t}_grad_x_act_s{k}@{l}" for k in range(3)]]

def run(stage):
    import torch, evaluate as ev_mod
    from common import load, splits, apply_mask
    ev_mod.BATCH.update(math=8, code=4, knowledge=8, code_humaneval=4)
    ev = splits()[1]; old, gm = np.load(f"{R}/masks.npz"), np.load(f"{R}/masks_gm.npz")
    model, tok = load(); out = f"{R}/ablation_{stage}_gm"; os.makedirs(out, exist_ok=True); names = todo(stage)
    for n, name in enumerate(names):
        path = f"{out}/{name}.json"
        if os.path.exists(path): continue
        start = time.time()
        keep = torch.ones(model.config.num_hidden_layers, model.config.intermediate_size, dtype=torch.bool)
        if name != "original": keep = ~torch.from_numpy((gm if name.startswith("random_") else old)[name])
        hooks = apply_mask(model, keep)
        res = {"condition": name, "ablated": int((~keep).sum()), "sets": {}}
        for t in EVAL_SETS:
            res["sets"][t] = ({"per_item": [{"id": x["id"], "loss": l} for x, l in zip(ev[t], ev_mod.tf_loss(model, tok, ev[t]))]}
                              if stage == "loss" else ev_mod.evaluate(model, tok, t, ev[t]))
        for h in hooks: h.remove()
        res["seconds"] = time.time() - start
        json.dump(res, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
        print(f"{n + 1}/{len(names)} {name} {res['seconds']:.0f}s", flush=True)

def report(stage):
    import csv
    from report import analyse, verdicts
    read = lambda d: {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f"{d}/*.json")}
    D = read(f"{R}/ablation_{stage}_gm")
    if stage == "loss":  # original and selected sets were already run on this GPU
        base = read(f"{R}/ablation_loss")
        D |= {n: base[n] for n in ["original"] + [f"selective_{t}_grad_x_act@{l}" for t in TASKS for l in LEVELS]}
    rows = analyse(D, stage, None)
    with open(f"{R}/summary_{stage}_gm.csv", "w") as f:
        w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r))); w.writeheader(); w.writerows(rows)
    gate = {t: stage == "loss" or t != "knowledge" for t in TASKS}
    v = verdicts(rows, gate); json.dump(v, open(f"{R}/verdicts_{stage}_gm.json", "w"), indent=1)
    for x in v:
        r = next(r for r in rows if (r["set"], r["level"], r["eval"]) == (x["set"], x["level"], x["task"]))
        print(f'{x["task"]:9} {x["level"]:<5} selected {r["value"]:.3f} random {r["value"] + (r["excess"] if stage == "generate" else -r["excess"]):.3f} excess {r["excess"]:.3f} pass {x["success"]}')
    print(f"{stage}: {sum(x['success'] for x in v)}/{len(v)} cells pass")

if __name__ == "__main__":
    {"masks": lambda: masks(), "loss": lambda: run("loss"), "generate": lambda: run("generate"), "report": lambda: report(sys.argv[2])}[sys.argv[1]]()
