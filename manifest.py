"""Provenance snapshot for one run: python manifest.py <label>."""
import glob, hashlib, json, os, platform, subprocess, sys, time
from importlib.metadata import version
ROOT = os.path.dirname(os.path.abspath(__file__))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
run = lambda *c: subprocess.run(c, capture_output=True, text=True).stdout.strip()
snap = glob.glob(f"{ROOT}/hf/hub/models--Qwen--Qwen3-0.6B/snapshots/*")[0]
m = {"label": sys.argv[1], "time": time.strftime("%F %T %z"), "os": platform.platform(), "python": platform.python_version(),
     "packages": {n: version(n) for n in ("torch", "transformers", "datasets", "numpy", "tokenizers", "huggingface_hub")},
     "gpu": run("nvidia-smi", "--query-gpu=name,driver_version,memory.total,power.limit", "--format=csv,noheader"),
     "other_gpu_processes": run("nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"),
     "model_revision": os.path.basename(snap),
     "model_files_sha256": {os.path.basename(f): sha(f) for f in sorted(glob.glob(f"{snap}/*"))},
     "code_sha256": {os.path.basename(f): sha(f) for f in sorted(glob.glob(f"{ROOT}/*.py"))},
     "datasets": sorted({p.split("/datasets/")[1] for p in glob.glob(f"{ROOT}/hf/datasets/*/*/*/*")})}
os.makedirs(f"{ROOT}/results/manifests", exist_ok=True)
json.dump(m, open(f"{ROOT}/results/manifests/{sys.argv[1]}_{time.strftime('%Y%m%d-%H%M%S')}.json", "w"), indent=1)
