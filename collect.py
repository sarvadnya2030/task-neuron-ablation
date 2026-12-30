"""Per-channel activation, downstream-contribution and gradient statistics for every calib set."""
import argparse, json, numpy as np, torch
import torch.nn.functional as F
from common import *
from evaluate import patient

def content_span(tok, x):
    """Token range of x["content"] inside the chat prompt (instruction and template excluded)."""
    s = tok.apply_chat_template([{"role": "user", "content": x["prompt"]}], tokenize=False,
                                add_generation_prompt=True, enable_thinking=False)
    a = s.rindex(x["content"].strip()); b = a + len(x["content"].strip())
    off = tok(s, add_special_tokens=False, return_offsets_mapping=True).offset_mapping
    idx = [i for i, (i0, i1) in enumerate(off) if i1 > a and i0 < b]
    return idx[0], idx[-1] + 1

def collect(model, tok, items):
    L, C = model.config.num_hidden_layers, model.config.intermediate_size
    acts, grads = [None] * L, [None] * L
    def hook(i):
        def f(_, args):
            a = args[0].detach().requires_grad_(True)   # cuts the graph here: enough for dL/da
            a.retain_grad(); acts[i] = a
            return (a,)
        return f
    hs = [l.mlp.down_proj.register_forward_pre_hook(hook(i)) for i, l in enumerate(model.model.layers)]
    # parameters are frozen, so make the embeddings require grad to carry the graph between layers
    hs.append(model.model.embed_tokens.register_forward_hook(lambda m, a, o: o.requires_grad_(True)))
    pos = ("prompt", "response")
    S = {p: {k: torch.zeros(L, C, dtype=torch.float64, device=model.device) for k in ("abs", "sq", "pos", "grad")} for p in pos}
    ntok = {p: 0 for p in pos}
    per_sample = {p: np.zeros((len(items), L, C), np.float16) for p in pos}
    lengths = []
    for n, x in enumerate(items):
        chat = chat_ids(tok, x["prompt"])
        start, end = content_span(tok, x)
        resp = tok(x["response"], add_special_tokens=False).input_ids[:600]
        ids = torch.tensor([chat + resp], device=model.device)
        span = {"prompt": slice(start, end), "response": slice(len(chat), ids.shape[1])}
        def forward_backward():
            logits = model(ids, use_cache=False).logits[0, len(chat) - 1:-1]
            F.cross_entropy(logits.float(), ids[0, len(chat):]).backward()
        patient(forward_backward)
        for p in pos:
            s = span[p]; ntok[p] += s.stop - s.start
            for i in range(L):
                a = acts[i].detach()[0, s]
                S[p]["abs"][i] += a.abs().sum(0); S[p]["sq"][i] += a.square().sum(0); S[p]["pos"][i] += (a > 0).sum(0)
                if p == "response":  # gradient is zero-information for prompt-only attribution here
                    S[p]["grad"][i] += (a * acts[i].grad[0, s]).abs().sum(0)
                per_sample[p][n, i] = a.abs().mean(0).cpu().numpy()
        lengths.append([end - start, len(resp)])
        acts[:] = [None] * L
        if (n + 1) % 100 == 0: print(f"  {n + 1}/{len(items)}", flush=True)
    for h in hs: h.remove()
    w = torch.stack([l.mlp.down_proj.weight.norm(dim=0) for l in model.model.layers]).double()
    out = {"lengths": np.array(lengths)}
    for p in pos:
        mean_abs = S[p]["abs"] / ntok[p]
        for k, v in (("mean_abs", mean_abs), ("rms", (S[p]["sq"] / ntok[p]).sqrt()), ("frac_pos", S[p]["pos"] / ntok[p]),
                     ("downstream", mean_abs * w), ("grad_x_act", S[p]["grad"] / ntok[p])):
            if not (p == "prompt" and k == "grad_x_act"):
                out[f"{p}_{k}"] = v.float().cpu().numpy()
        out[f"{p}_sample_mean_abs"] = per_sample[p]
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int); a = ap.parse_args()
    cal, _ = splits()
    model, tok = load()
    os.makedirs(f"{ROOT}/results/activations", exist_ok=True)
    for name, items in cal.items():
        if name == "code_val": continue
        print(name, flush=True)
        r = collect(model, tok, items[:a.limit])
        assert all(np.isfinite(v).all() for v in r.values())
        np.savez_compressed(f"{ROOT}/results/activations/{name}{'_smoke' if a.limit else ''}.npz", **r)
