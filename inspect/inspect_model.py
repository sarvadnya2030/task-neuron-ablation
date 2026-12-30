"""Pre-flight: module names, shapes, and numerical check of the gated MLP representation."""
import json, os, inspect, torch, transformers
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3 import modeling_qwen3 as mq

path = snapshot_download("Qwen/Qwen3-0.6B")
rev = os.path.basename(path)
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
print("revision", rev, "| torch", torch.__version__, "| transformers", transformers.__version__)
print(inspect.getsource(mq.Qwen3MLP))
c = model.config
print({k: getattr(c, k) for k in ("num_hidden_layers","hidden_size","intermediate_size","hidden_act","tie_word_embeddings","num_attention_heads","vocab_size","max_position_embeddings")})
print(model.model.layers[0])
for n, p in model.model.layers[0].mlp.named_parameters(): print("model.layers.0.mlp." + n, tuple(p.shape))
total = sum(p.numel() for p in model.parameters())
mlp = sum(p.numel() for l in model.model.layers for p in l.mlp.parameters())
print(f"params total={total:,} mlp={mlp:,} ({mlp/total:.1%})")

# down_proj's input must equal SiLU(gate x) * up x, bit for bit
seen = {}
m = model.model.layers[5].mlp
h = [m.register_forward_pre_hook(lambda _, a: seen.__setitem__("x", a[0])),
     m.down_proj.register_forward_pre_hook(lambda _, a: seen.__setitem__("a", a[0])),
     m.register_forward_hook(lambda _, a, o: seen.__setitem__("y", o))]
ids = tok("What is 17 * 23?", return_tensors="pt")
with torch.no_grad():
    base = model(**ids).logits
    a = torch.nn.functional.silu(m.gate_proj(seen["x"])) * m.up_proj(seen["x"])
for x in h: x.remove()
assert torch.equal(a, seen["a"]) and torch.equal(m.down_proj(a), seen["y"])
print("OK: down_proj pre-hook == SiLU(gate x) * up x;  shape", tuple(a.shape), "| negative fraction", round((a < 0).float().mean().item(), 3))

# FP16/BF16 vs FP32 drift on the same prompt
for dt in (torch.float16, torch.bfloat16):
    mm = AutoModelForCausalLM.from_pretrained(path, dtype=dt).cuda().eval()
    with torch.no_grad(): out = mm(**ids.to("cuda")).logits.float().cpu()
    ids = ids.to("cpu")
    print(dt, "max |logit diff| vs fp32:", round((out - base).abs().max().item(), 3), "| argmax agreement:", (out.argmax(-1) == base.argmax(-1)).float().mean().item())
    del mm; torch.cuda.empty_cache()
print("bf16 supported:", torch.cuda.is_bf16_supported(), "| gpu", torch.cuda.get_device_name())
