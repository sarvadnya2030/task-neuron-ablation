"""Random controls matched on count, layer and activation-size decile, with a quality report."""
import numpy as np

def matched_random(target, magnitude, seed, bins=10):
    """target: bool [layers, channels]. Returns (mask of same per-layer count, report rows)."""
    rng = np.random.default_rng(seed)
    out = np.zeros_like(target)
    report = []
    for l in range(target.shape[0]):
        rank = magnitude[l].argsort().argsort()
        b = rank * bins // len(rank)
        short = []
        for k in range(bins):
            need = int((target[l] & (b == k)).sum())
            if not need: continue
            pool = np.flatnonzero((b == k) & ~target[l] & ~out[l])
            take = min(need, len(pool))
            out[l, rng.choice(pool, take, replace=False)] = True
            report.append({"layer": l, "bin": k, "needed": need, "matched": take, "pool": len(pool), "flag": take < need})
            short += [k] * (need - take)
        for k in short:  # nearest decile, so the count still matches; already flagged above
            pool = np.flatnonzero(~target[l] & ~out[l])
            if not len(pool):  # over half the layer is targeted: a same-size disjoint control does not exist
                break
            d = np.abs(b[pool] - k)
            out[l, rng.choice(pool[d == d.min()])] = True
    return out, report

if __name__ == "__main__":
    g = np.random.default_rng(0)
    mag = g.random((3, 1000))
    t = g.random((3, 1000)) < 0.1
    m, rep = matched_random(t, mag, 1)
    assert (m.sum(1) == t.sum(1)).all() and not (m & t).any() and not any(r["flag"] for r in rep)
    t = mag > 0.75  # whole top deciles targeted: matching is impossible and must be flagged
    m, rep = matched_random(t, mag, 1)
    assert (m.sum(1) == t.sum(1)).all() and not (m & t).any() and any(r["flag"] for r in rep)
    t = np.zeros((3, 1000), bool); t[0, :700] = True
    m, rep = matched_random(t, mag, 1)
    assert m[0].sum() == 300 and not (m & t).any()  # short by design, never overlapping
    print("OK matched")
