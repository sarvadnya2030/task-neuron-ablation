"""Batched loss equals one-by-one loss; which generation batch fits."""
import time, torch
from common import *
import evaluate as E
_, ev = splits()
model, tok = load()
for t in EVAL_SETS:
    a = E.tf_loss(model, tok, ev[t][:32], bs=1); t0 = time.time(); b = E.tf_loss(model, tok, ev[t][:32], bs=16)
    print(t, "max |batched - single| =", f"{max(abs(x - y) for x, y in zip(a, b)):.2e}", f"{time.time() - t0:.1f}s")
long = sorted(ev["math"], key=lambda x: -len(x["prompt"]))[:16]
enc = tok.pad({"input_ids": [chat_ids(tok, x["prompt"]) for x in long]}, return_tensors="pt").to("cuda")
torch.cuda.reset_peak_memory_stats(); t0 = time.time()
model.generate(**enc, max_new_tokens=512, min_new_tokens=512, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
print(f"worst case batch 16 x 512 new tokens OK: {time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
