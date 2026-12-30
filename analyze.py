"""Activations -> channel sets, matched-random masks, metric comparison, overlap, figures.
Selection rules were written before any activation statistics were seen."""
import json, itertools, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROOT, TASKS
from matched import matched_random

LEVELS = (0.005, 0.01, 0.02, 0.05, 0.10, 0.25)
METRICS = ("grad_x_act", "mean_abs", "downstream")   # first is primary (pre-declared)
SEEDS = range(5)
SURFACE = ("fmt_numbers", "fmt_codesyntax")

def top(score, k, eligible=None):
    s = score.ravel().astype(float).copy()
    if eligible is not None: s[~eligible.ravel()] = -np.inf
    idx = np.argsort(-s, kind="stable")[:k]
    m = np.zeros(s.size, bool); m[idx[np.isfinite(s[idx])]] = True
    return m.reshape(score.shape)

def engagement(M, t):
    """Margin over the task's own copy control only, so one channel may serve several tasks."""
    spec = (M[t] - M[f"copy_{t}"]) / (M[t] + 1e-12)
    eligible = (spec > 0) & (M[t] > np.median(M[t], axis=1, keepdims=True))
    for c in SURFACE:
        if c in M: eligible &= M[t] > M[c]
    return spec, eligible

def per_layer_scale(x):
    return x / (x.mean(1, keepdims=True) + 1e-12)

def specificity(M, t):
    """Margin over the other tasks and the task's own copy control; surface controls must also be beaten."""
    other = np.max([M[u] for u in TASKS if u != t] + [M[f"copy_{t}"]], axis=0)
    spec = (M[t] - other) / (M[t] + 1e-12)
    eligible = (spec > 0) & (M[t] > np.median(M[t], axis=1, keepdims=True))
    for c in SURFACE:
        if c in M: eligible &= M[t] > M[c]
    return spec, eligible

def spearman(a, b):
    ra, rb = a.ravel().argsort().argsort(), b.ravel().argsort().argsort()
    return float(np.corrcoef(ra, rb)[0, 1])

if __name__ == "__main__":
    names = [*TASKS, *[f"copy_{t}" for t in TASKS], *SURFACE, "style_knowledge_long", "style_knowledge_code", "style_math_short"]
    Z = {n: np.load(f"{ROOT}/results/activations/{n}.npz") for n in names}
    N = TASKS[0]
    shape = Z[N]["response_mean_abs"].shape
    # surface controls are copy tasks, so their response positions are the comparable ones
    V = {m: {n: per_layer_scale(Z[n][f"response_{m}"]) for n in names} for m in METRICS}
    pooled = np.mean([Z[t]["response_mean_abs"] for t in TASKS], axis=0)
    masks, info = {}, {"levels": LEVELS, "primary_metric": METRICS[0], "sets": {}, "match": {}, "metric_agreement": {}}
    for level in LEVELS:
        k = round(level * pooled.size)
        sets = {}
        for t in TASKS:
            for m in METRICS:
                spec, el = specificity(V[m], t)
                sets[f"selective_{t}_{m}"] = top(spec, k, el)
            spec, el = engagement(V[METRICS[0]], t)
            sets[f"engaged_{t}"] = top(spec, k, el)
            sets[f"highest_{t}"] = top(V[METRICS[0]][t], k)
            sets[f"lowest_{t}"] = top(-V[METRICS[0]][t], k)
        sets["shared"] = top(np.min([V[METRICS[0]][t] for t in TASKS], axis=0), k)
        sets["lowest_global"] = top(-pooled, k)
        for name, s in sets.items():
            key = f"{name}@{level}"
            masks[key] = s
            info["sets"][key] = {"requested": k, "selected": int(s.sum()), "per_layer": s.sum(1).tolist()}
            if name.startswith(("selective", "engaged", "highest")) or name == "shared":
                for seed in SEEDS:
                    r, rep = matched_random(s, pooled, seed)
                    masks[f"random_{name}_s{seed}@{level}"] = r
                    info["match"][f"{key}/s{seed}"] = {"needed": sum(x["needed"] for x in rep), "matched": sum(x["matched"] for x in rep),
                                                       "flagged_cells": sum(x["flag"] for x in rep), "cells": rep if seed == 0 else None}
        J = lambda a, b: float((sets[a] & sets[b]).sum() / max(1, (sets[a] | sets[b]).sum()))
        info["metric_agreement"][str(level)] = {
            "jaccard_between_metrics": {t: {f"{a}~{b}": J(f"selective_{t}_{a}", f"selective_{t}_{b}") for a, b in itertools.combinations(METRICS, 2)} for t in TASKS},
            "jaccard_between_tasks_top_importance": {f"{a}~{b}": J(f"highest_{a}", f"highest_{b}") for a, b in itertools.combinations(TASKS, 2)},
            "jaccard_between_tasks_selective": {f"{a}~{b}": J(f"selective_{a}_{METRICS[0]}", f"selective_{b}_{METRICS[0]}") for a, b in itertools.combinations(TASKS, 2)},
            "jaccard_between_tasks_engaged": {f"{a}~{b}": J(f"engaged_{a}", f"engaged_{b}") for a, b in itertools.combinations(TASKS, 2)},
            "chance_jaccard": level / (2 - level)}
    info["spearman_between_metrics"] = {t: {f"{a}~{b}": spearman(Z[t][f"response_{a}"], Z[t][f"response_{b}"]) for a, b in itertools.combinations(METRICS, 2)} for t in TASKS}
    info["cosine_between_profiles"] = {p: {f"{a}~{b}": float((x := Z[a][f"{p}_mean_abs"].ravel()) @ (y := Z[b][f"{p}_mean_abs"].ravel()) / np.linalg.norm(x) / np.linalg.norm(y))
                                           for a, b in itertools.combinations(names, 2)} for p in ("prompt", "response")}
    info["token_lengths_prompt_response"] = {n: np.percentile(Z[n]["lengths"], [10, 50, 90], axis=0).tolist() for n in names}
    np.savez_compressed(f"{ROOT}/results/masks.npz", **masks)
    json.dump(info, open(f"{ROOT}/results/importance.json", "w"), indent=1)

    fig, ax = plt.subplots(2, 3, figsize=(15, 8), squeeze=False)
    for i, t in enumerate(TASKS):
        spec, el = specificity(V[METRICS[0]], t)
        ax[0, i].imshow(np.sort(V[METRICS[0]][t], axis=1)[:, ::-1][:, :200], aspect="auto")
        ax[0, i].set(title=f"{t}: top-200 {METRICS[0]} per layer (scaled)", xlabel="rank", ylabel="layer")
        ax[1, i].barh(range(shape[0]), el.sum(1)); ax[1, i].invert_yaxis()
        ax[1, i].set(title=f"{t}: channels passing all controls", ylabel="layer")
    fig.tight_layout(); fig.savefig(f"{ROOT}/results/specialization.png", dpi=120)
    print("eligible channels:", {t: int(specificity(V[METRICS[0]], t)[1].sum()) for t in TASKS})
