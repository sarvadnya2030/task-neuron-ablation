"""Paired comparisons on the same eval items (ids must match)."""
import math, numpy as np

def mcnemar_exact(a, b):
    """Two-sided exact p-value from the discordant pairs."""
    n01, n10 = int((~a & b).sum()), int((a & ~b).sum())
    n = n01 + n10
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(n01, n10) + 1)) / 2 ** n)

def paired(a_items, b_items, boot=10000, seed=0):
    """b minus a: accuracy and teacher-forced loss, each with a paired bootstrap 95% CI."""
    assert [x["id"] for x in a_items] == [x["id"] for x in b_items], "not the same examples"
    a, b = (np.array([x["ok"] for x in s]) for s in (a_items, b_items))
    idx = np.random.default_rng(seed).integers(0, len(a), (boot, len(a)))
    out = {"n": len(a), "mcnemar_p": mcnemar_exact(a, b)}
    for name, d in (("acc", b.astype(float) - a), ("loss", np.array([y["loss"] - x["loss"] for x, y in zip(a_items, b_items)]))):
        out[f"d_{name}"] = float(d.mean())
        out[f"d_{name}_ci"] = [float(q) for q in np.quantile(d[idx].mean(1), [0.025, 0.975])]
    return out

if __name__ == "__main__":
    mk = lambda oks: [{"id": i, "ok": o, "loss": 1.0 + (not o)} for i, o in enumerate(oks)]
    r = paired(mk([True] * 20), mk([False] * 6 + [True] * 14))
    assert r["d_acc"] == -0.3 and r["mcnemar_p"] == 2 / 2 ** 6 and r["d_acc_ci"][1] < 0 < r["d_loss"]
    assert paired(mk([True, False]), mk([True, False]))["mcnemar_p"] == 1.0
    print("OK stats")
