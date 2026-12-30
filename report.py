"""Paired statistics and the pre-declared success criterion. Rules written before any ablation result existed.
python report.py loss|generate"""
import csv, glob, json, os, sys, numpy as np
from common import ROOT, TASKS, EVAL_SETS
from stats import paired

B = 10000

def boot_mean(d, seed=0):
    idx = np.random.default_rng(seed).integers(0, len(d), (B, len(d)))
    return float(d.mean()), np.quantile(d[idx].mean(1), [0.025, 0.975]).tolist()

def sign_flip_p(d, seed=0):
    """Paired randomization test, two-sided; works for fractional per-item differences (seed-averaged controls)."""
    s = np.random.default_rng(seed).choice([-1.0, 1.0], (B, len(d)))
    return float((1 + (np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12).sum()) / (B + 1))

def holm(ps):
    order = np.argsort(ps); out = np.empty(len(ps)); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i])); out[i] = run
    return out.tolist()

def values(res, s, key, ids):
    items = res["sets"][s]["per_item"]
    assert [x["id"] for x in items] == ids, "not the same examples"
    return np.array([x[key] for x in items], float)

def analyse(R, stage, levels):
    key = "loss" if stage == "loss" else "ok"
    worse = 1 if stage == "loss" else -1          # positive "damage" = higher loss or lower accuracy
    base = R["original"]
    ids = {s: [x["id"] for x in base["sets"][s]["per_item"]] for s in EVAL_SETS}
    rows = []
    for name, res in R.items():
        kind, _, level = name.partition("@")
        if name == "original" or kind.startswith("random_"): continue
        rand = [R[k] for k in (f"random_{kind}_s{i}@{level}" for i in range(5)) if k in R]
        for s in EVAL_SETS:
            v0, v = values(base, s, key, ids[s]), values(res, s, key, ids[s])
            d, ci = boot_mean(worse * (v - v0))
            row = {"set": kind, "level": float(level), "eval": s, "n": len(v), "ablated": res["ablated"],
                   "baseline": float(v0.mean()), "value": float(v.mean()), "damage": d, "damage_lo": ci[0], "damage_hi": ci[1], "seeds": len(rand)}
            if rand:
                r = np.mean([values(x, s, key, ids[s]) for x in rand], axis=0)
                diff = worse * (v - r)
                e, eci = boot_mean(diff)
                row["random_ablated"] = min(x["ablated"] for x in rand)
                row["count_matched"] = row["random_ablated"] == row["ablated"]
                row |= {"random_damage": float((worse * (r - v0)).mean()), "excess": e, "excess_lo": eci[0], "excess_hi": eci[1], "p": sign_flip_p(diff)}
            if stage == "generate":
                row["mcnemar_p_vs_original"] = paired(base["sets"][s]["per_item"], res["sets"][s]["per_item"], boot=10)["mcnemar_p"]
            rows.append(row)
    for t in TASKS:                                # Holm within each targeted task
        fam = [r for r in rows if (r["set"].startswith(f"selective_{t}_") or r["set"] == f"engaged_{t}") and "p" in r]
        for r, p in zip(fam, holm([r["p"] for r in fam]) if fam else []): r["p_holm"] = p
    return rows

def verdicts(rows, gate):
    """Success for task t at a level: own-task damage exceeds matched-random (CI > 0, Holm p < 0.05)
    AND exceeds the damage to each other task (bootstrap over two independent item sets, CI > 0)."""
    by = {(r["set"], r["level"], r["eval"]): r for r in rows}
    out = []
    for t in TASKS:
        for (kind, level, s), r in by.items():
            if not (kind.startswith(f"selective_{t}_") or kind == f"engaged_{t}") or s != t: continue
            others = [by[(kind, level, u)] for u in TASKS if u != t]
            spread = lambda x: (x["damage_hi"] - x["damage_lo"]) / 3.92     # normal approximation to the bootstrap SE
            beats_tasks = all(r["damage"] - u["damage"] > 1.96 * np.hypot(spread(r), spread(u)) for u in others)
            beats_random = r.get("excess_lo", -1) > 0 and r.get("p_holm", 1) < 0.05 and r.get("count_matched", True)
            out.append({"task": t, "set": kind, "level": level, "gated_out": not gate[t],
                        "beats_matched_random": bool(beats_random), "beats_other_tasks": bool(beats_tasks),
                        "success": bool(beats_random and beats_tasks and gate[t])})
    return out

if __name__ == "__main__":
    stage = sys.argv[1]
    R = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f"{ROOT}/results/ablation_{stage}/*.json")}
    B0 = json.load(open(f"{ROOT}/results/baseline.json"))["tasks"]
    # accuracy gate applies to accuracy claims; loss stays interpretable for every task
    gate = {t: stage == "loss" or (B0[t]["accuracy"] >= 0.2 and B0[t]["accuracy"] * B0[t]["n"] >= 40) for t in TASKS}
    rows = analyse(R, stage, None)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(f"{ROOT}/results/summary_{stage}.csv", "w") as f:
        w = csv.DictWriter(f, cols); w.writeheader(); w.writerows(rows)
    v = verdicts(rows, gate)
    json.dump({"conditions": len(R), "gate": gate, "verdicts": v}, open(f"{ROOT}/results/verdicts_{stage}.json", "w"), indent=1)
    if stage == "generate":
        a = R["original"]["sets"]
        print("original run vs baseline accuracy:", {t: (round(a[t]["accuracy"], 4), round(B0[t]["accuracy"], 4)) for t in B0})
    print(f"{len(R)} conditions, {len(rows)} rows, {sum(x['success'] for x in v)}/{len(v)} task-level cells meet the criterion")
