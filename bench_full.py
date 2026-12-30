"""One complete loss condition on all eval sets: proves it fits and times it."""
import time, torch
from common import *
import evaluate as E
_, ev = splits()
model, tok = load()
for t in EVAL_SETS:
    t0 = time.time(); l = E.tf_loss(model, tok, ev[t])
    print(t, len(l), f"mean loss {sum(l) / len(l):.4f}", f"{time.time() - t0:.1f}s", f"peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    i = max(range(len(ev[t])), key=lambda i: len(ev[t][i]["prompt"]))
    print(t, "longest item |batched - single| =", f"{abs(E.tf_loss(model, tok, [ev[t][i]], bs=1)[0] - l[i]):.2e}")
