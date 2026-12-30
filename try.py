"""Flip the switches yourself (CPU). python try.py math|code|knowledge "your question" [0.005|0.05|0.25]"""
import os, sys
os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", HF_HOME=os.path.join(os.path.dirname(os.path.abspath(__file__)), "hf"))
import numpy as np, torch
from common import ROOT, load, apply_mask, chat_ids

task, question = sys.argv[1], sys.argv[2]
level = sys.argv[3] if len(sys.argv) > 3 else "0.05"
torch.set_num_threads(4)
masks = np.load(f"{ROOT}/results/masks.npz")
model, tok = load(device="cpu")
ids = torch.tensor([chat_ids(tok, question)])
name = f"selective_{task}_grad_x_act"
for title, key in (("ALL SWITCHES ON", None), (f"{task.upper()} SWITCHES OFF", f"{name}@{level}"), ("RANDOM SWITCHES OFF", f"random_{name}_s0@{level}")):
    hooks = apply_mask(model, ~torch.from_numpy(masks[key])) if key else []
    out = model.generate(ids, max_new_tokens=120, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
    for h in hooks: h.remove()
    print(f"\n===== {title} =====\n{tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()}", flush=True)
