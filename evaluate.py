"""Held-out evaluation: accuracy, teacher-forced loss, generation length, latency, peak VRAM."""
import argparse, json, os, subprocess, time, torch, transformers
import torch.nn.functional as F
from concurrent.futures import ThreadPoolExecutor
from common import *

# fixed per eval set for every condition (code prompts and answers are longer)
BATCH = {"math": 32, "code": 32, "knowledge": 32, "code_humaneval": 16}  # generation

def patient(f):
    """Another program may grab GPU memory for a while: wait and redo the same batch, same settings."""
    for attempt in range(120):
        try:
            return f()
        except torch.OutOfMemoryError:
            others = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout.split()
            if not set(others) - {str(os.getpid())}:
                raise  # nobody else is on the card: our own batch is too big, waiting cannot help
            print(f"  GPU memory taken by another process, retry {attempt + 1} in 60 s", flush=True)
        torch.cuda.empty_cache(); time.sleep(60)
    return f()

@torch.no_grad()
def tf_loss(model, tok, items, bs=16):
    """Mean per-token NLL of the gold response, per item. Right padding: a causal model's earlier positions ignore it."""
    seqs = [(chat_ids(tok, x["prompt"]), tok(x["response"], add_special_tokens=False).input_ids[:600]) for x in items]
    order = sorted(range(len(items)), key=lambda i: -len(seqs[i][0]) - len(seqs[i][1]))  # similar lengths together
    out = [None] * len(items)
    k = 0
    while k < len(order):
        n = len(seqs[order[k]][0]) + len(seqs[order[k]][1])          # longest in this batch (sorted)
        size = max(1, min(bs, bs * 700 * 700 // (n * n)))            # attention memory grows with size * length^2
        idx = order[k:k + size]; k += size
        ids = torch.full((len(idx), n), tok.pad_token_id, device=model.device)
        for row, i in enumerate(idx):
            p, r = seqs[i]; ids[row, :len(p) + len(r)] = torch.tensor(p + r, device=model.device)
        hidden = patient(lambda: model.model(ids, use_cache=False).last_hidden_state)
        for row, i in enumerate(idx):
            p, r = seqs[i]
            logits = model.lm_head(hidden[row, len(p) - 1:len(p) + len(r) - 1])  # answer positions only: saves GBs
            out[i] = F.cross_entropy(logits.float(), ids[row, len(p):len(p) + len(r)]).item()
    return out

@torch.no_grad()
def generate(model, tok, items, max_new, bs):
    texts, lens, secs = [], [], 0.0
    ids, chunks = [chat_ids(tok, x["prompt"]) for x in items], []
    for i in range(0, len(items), bs):  # one very long prompt pads the whole batch: split those batches in small groups
        step = 8 if max(map(len, ids[i:i + bs])) > 800 else bs
        chunks += [ids[j:min(j + step, i + bs)] for j in range(i, min(i + bs, len(items)), step)]
    for chunk in chunks:
        enc = tok.pad({"input_ids": chunk}, return_tensors="pt").to("cuda")
        t = time.time()
        g = patient(lambda: model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None, top_k=None,
                                           pad_token_id=tok.pad_token_id))[:, enc.input_ids.shape[1]:]
        secs += time.time() - t
        texts += tok.batch_decode(g, skip_special_tokens=True)
        lens += (g != tok.pad_token_id).sum(1).tolist()
        print(f"  {len(texts)}/{len(items)}", flush=True)
    return texts, lens, secs

def evaluate(model, tok, task, items):
    bs = BATCH[task]
    torch.cuda.reset_peak_memory_stats()
    loss = tf_loss(model, tok, items)
    texts, lens, secs = generate(model, tok, items, MAX_NEW[task], bs)
    with ThreadPoolExecutor(8) as pool:  # code tests are separate sandboxed processes; order is preserved
        ok = list(pool.map(SCORE[task], texts, items))
    return {"task": task, "n": len(items), "accuracy": sum(ok) / len(ok), "tf_loss": sum(loss) / len(loss),
            "gen_tokens_mean": sum(lens) / len(lens), "hit_max_new": sum(l >= MAX_NEW[task] for l in lens) / len(lens),
            "sec_per_item_batched": secs / len(items), "batch_size": bs,
            "peak_vram_gb": torch.cuda.max_memory_allocated() / 2**30,
            "per_item": [{"id": x["id"], "ok": o, "loss": l, "len": n, "out": t} for x, o, l, n, t in zip(items, ok, loss, lens, texts)]}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{ROOT}/results/baseline.json")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    cal, ev = splits()
    model, tok = load()
    res = {"model": MODEL, "revision": REV, "torch": torch.__version__, "transformers": transformers.__version__,
           "gpu": torch.cuda.get_device_name(), "dtype": "float32", "tasks": {}}
    if os.path.exists(a.out):
        res["tasks"] = json.load(open(a.out))["tasks"]  # resume: finished sets are kept as they are
    for t in EVAL_SETS:
        if t in res["tasks"]: continue
        print(t, flush=True)
        res["tasks"][t] = evaluate(model, tok, t, ev[t][:a.limit])
        json.dump(res, open(a.out, "w"), indent=1)
        print({k: v for k, v in res["tasks"][t].items() if k != "per_item"}, flush=True)
