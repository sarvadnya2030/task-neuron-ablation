"""Instrumentation validation (CPU): collector numbers vs independent recomputation, gradient vs finite difference, mask."""
import torch, numpy as np, torch.nn.functional as F
from common import *
from collect import collect, content_span

torch.manual_seed(0)
cal, _ = splits()
model, tok = load(device="cpu")
x = cal["math"][0]
s, e = content_span(tok, x)
chat = chat_ids(tok, x["prompt"])
assert tok.decode(chat[s:e]).strip() == x["content"].strip(), repr(tok.decode(chat[s:e]))
resp = tok(x["response"], add_special_tokens=False).input_ids[:600]
ids = torch.tensor([chat + resp])
r = collect(model, tok, [x])

# independent recomputation from the MLP input, not from the down_proj hook
L = 7
m = model.model.layers[L].mlp
seen = {}
h = m.register_forward_pre_hook(lambda _, a: seen.__setitem__("x", a[0]))
with torch.no_grad():
    base = model(ids).logits
    a = F.silu(m.gate_proj(seen["x"])) * m.up_proj(seen["x"])
h.remove()
A = a[0, s:e].double()
np.testing.assert_allclose(r["prompt_mean_abs"][L], A.abs().mean(0), rtol=1e-4)
np.testing.assert_allclose(r["prompt_rms"][L], A.square().mean(0).sqrt(), rtol=1e-4)
brute = torch.stack([(m.down_proj.weight * a[0, t]).norm(dim=0) for t in range(s, e)]).mean(0)
np.testing.assert_allclose(r["prompt_downstream"][L], brute, rtol=1e-4)
print("OK collector: mean|a|, RMS, downstream match brute force")

# gradient: first-order prediction of the loss change from scaling one channel on response tokens
def loss_with(scale=None, j=None):
    def hook(_, args):
        v = args[0].clone(); v[0, len(chat):, j] *= scale
        return (v,)
    h = m.down_proj.register_forward_pre_hook(hook) if scale is not None else None
    logits = model(ids).logits[0, len(chat) - 1:-1]
    if h: h.remove()
    return F.cross_entropy(logits.double(), ids[0, len(chat):])

j = int(a[0, len(chat):].abs().mean(0).argmax())
act = {}
h = m.down_proj.register_forward_pre_hook(lambda _, args: act.__setitem__("a", args[0].requires_grad_(True)) or None)
model.model.embed_tokens.weight.requires_grad_(True)
l0 = loss_with(); g, = torch.autograd.grad(l0, act["a"]); h.remove()
model.model.embed_tokens.weight.requires_grad_(False)
pred = (g[0, len(chat):, j] * a[0, len(chat):, j]).sum().item()
with torch.no_grad():
    fd = (loss_with(1.01, j) - loss_with(0.99, j)).item() / 0.02
print(f"gradient: autograd {pred:.6f} vs finite difference {fd:.6f}")
assert abs(pred - fd) <= 0.05 * abs(pred) + 1e-4

# mask: all-ones is a no-op; zeroing channel j removes exactly W[:, j] * a_j
keep = torch.ones(model.config.num_hidden_layers, model.config.intermediate_size, dtype=torch.bool)
with torch.no_grad():
    for h in (hs := apply_mask(model, keep)): pass
    assert torch.equal(model(ids).logits, base)
    for h in hs: h.remove()
    keep[L, j] = False
    y = {}
    before = m(seen["x"])
    hs = apply_mask(model, keep); after = m(seen["x"])
    for h in hs: h.remove()
    np.testing.assert_allclose(before - after, a[..., j:j + 1] * m.down_proj.weight[:, j], atol=1e-4)
print("OK mask")
