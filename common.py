"""Shared config, data splits, prompts, scoring and channel masking."""
import json, os, random, re, resource, string, subprocess
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("HF_HOME", f"{ROOT}/hf")
MODEL, REV = "Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"
TASKS = ("math", "code", "knowledge")
EVAL_SETS = ("math", "code", "knowledge", "code_humaneval")  # "code" = MBPP, format-matched to calibration
N_CAL, N_EVAL = 300, {"math": 200, "code": 200, "knowledge": 300, "code_humaneval": 164}
N_VAL = 90  # MBPP validation split: for choosing thresholds, never for reporting
MAX_NEW = {"math": 512, "code": 512, "knowledge": 32, "code_humaneval": 512}

def load(dtype=torch.float32, device="cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=dtype).to(device).eval()
    model.requires_grad_(False)
    if device == "cuda":  # hold the free VRAM in PyTorch's cache so other programs (Ollama) cannot claim it
        spare = torch.cuda.mem_get_info()[0] - 300 * 2**20
        if spare > 0:
            torch.empty(spare, dtype=torch.uint8, device="cuda")  # freed at once, stays reserved by this process
    return model, tok

def chat_ids(tok, prompt):
    s = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                add_generation_prompt=True, enable_thinking=False)
    return tok(s, add_special_tokens=False).input_ids

# ---- data ----
def _math(r):
    body, gold = r["answer"].split("####")
    gold = gold.strip().replace(",", "")
    return {"content": r["question"], "gold": gold,
            "prompt": "Solve step by step. End with 'Answer: <number>'.\n\n" + r["question"],
            "response": re.sub(r"<<.*?>>", "", body).strip() + f"\nAnswer: {gold}"}

def _code_prompt(text):
    return "Complete this Python task. Reply with the full function in one ```python block.\n\n" + text

def _mbpp(r):
    text = r["text"] + "\nIt must pass: " + r["test_list"][0]
    return {"content": text, "prompt": _code_prompt(text), "response": f"```python\n{r['code']}\n```",
            "tests": r["test_list"], "setup": r["test_setup_code"]}

def _humaneval(r):
    return {"content": r["prompt"], "prompt": _code_prompt(r["prompt"]),
            "response": f"```python\n{r['prompt']}{r['canonical_solution']}\n```",
            "test": r["test"], "entry_point": r["entry_point"], "stub": r["prompt"]}

def _trivia(r):
    return {"content": r["question"], "prompt": "Answer with only the name or short phrase.\n\n" + r["question"],
            "response": r["answer"]["value"], "gold": r["answer"]["aliases"]}

def _copy(text):
    return {"content": text, "prompt": "Repeat the following text exactly:\n\n" + text, "response": text}

def splits(seed=0):
    """calib (incl. controls) and eval. Calibration and evaluation never share a question."""
    from datasets import load_dataset
    rng = random.Random(seed)
    norm = lambda s: " ".join(s.lower().split())
    def take(name, cfg, split, fn, n, seen):
        rows = list(load_dataset(name, cfg, split=split)); rng.shuffle(rows)
        out = []
        for r in rows:
            x = fn(r); k = norm(x["content"])
            if k not in seen:
                seen.add(k); out.append({**x, "id": str(r.get("task_id", r.get("question_id", x["content"][:80])))})
            if len(out) == n: break
        return out
    seen = set()
    ev = {"math": take("openai/gsm8k", "main", "test", _math, N_EVAL["math"], seen),
          "code": take("google-research-datasets/mbpp", "full", "test", _mbpp, N_EVAL["code"], seen),
          "code_humaneval": take("openai/openai_humaneval", None, "test", _humaneval, N_EVAL["code_humaneval"], seen),
          "knowledge": take("mandarjoshi/trivia_qa", "rc.nocontext", "validation", _trivia, N_EVAL["knowledge"], seen)}
    cal = {"math": take("openai/gsm8k", "main", "train", _math, N_CAL, seen),
           "code": take("google-research-datasets/mbpp", "full", "train", _mbpp, N_CAL, seen),
           "knowledge": take("mandarjoshi/trivia_qa", "rc.nocontext", "validation", _trivia, N_CAL, seen)}
    cal["code_val"] = take("google-research-datasets/mbpp", "full", "validation", _mbpp, N_VAL, seen)
    # output-style controls: same questions, different answer style
    k = cal["knowledge"]
    def style(x, instruction, response):
        return {"content": x["content"], "prompt": instruction + "\n\n" + x["content"], "response": response}
    cal["style_knowledge_long"] = [style(x, "Answer and explain your answer in a few sentences.",
        f"This question asks about a specific fact. Thinking about what is being described, the answer is {x['response']}. That is the name usually given in reference sources.") for x in k]
    cal["style_knowledge_code"] = [style(x, "Answer inside a ```python block as a string variable.", f"```python\nanswer = {json.dumps(x['response'])}\n```") for x in k]
    cal["style_math_short"] = [style(x, "Reply with only the final number.", x["gold"]) for x in cal["math"]]
    # content-matched controls: same text, no solving
    for t in TASKS:
        cal[f"copy_{t}"] = [_copy(x["content"]) for x in cal[t]]
    # surface-format controls: digits without maths, code syntax without programming
    cal["fmt_numbers"] = [_copy("Shelf codes on file: " + ", ".join(str(rng.randint(2, 999)) for _ in range(rng.randint(8, 30))) + ".")
                          for _ in range(N_CAL)]
    cal["fmt_codesyntax"] = [_copy("record = {\n    \"question\": %s,\n    \"answer\": %s,\n}" % (json.dumps(x["content"]), json.dumps(x["response"])))
                             for x in cal["knowledge"]]
    return cal, ev

# ---- channel mask (gated intermediate = input of down_proj) ----
def apply_mask(model, keep):
    """keep: bool tensor [layers, channels]; returns hook handles."""
    def hook(k):
        return lambda _, args: (args[0] * k.to(args[0].dtype),)
    return [l.mlp.down_proj.register_forward_pre_hook(hook(keep[i].to(args_dev(l)))) for i, l in enumerate(model.model.layers)]

def args_dev(layer):
    return layer.mlp.down_proj.weight.device

# ---- scoring ----
def score_math(out, x):
    out = out.replace(",", "")
    m = re.findall(r"Answer:\s*\$?(-?\d+(?:\.\d+)?)", out) or re.findall(r"-?\d+(?:\.\d+)?", out)
    return bool(m) and abs(float(m[-1]) - float(x["gold"])) < 1e-6

def _words(s):
    s = "".join(c for c in s.lower() if c not in string.punctuation)
    return " " + " ".join(w for w in s.split() if w not in ("a", "an", "the")) + " "

def score_knowledge(out, x):
    first = _words(out.strip().split("\n")[0])
    return any(_words(a) in first for a in x["gold"] if a.strip())

def run_sandboxed(program, timeout=10):
    """Model-written code: no network, no home directory, read-only /usr, 1 GB memory."""
    cmd = ["bwrap", "--unshare-all", "--die-with-parent", "--ro-bind", "/usr", "/usr",
           "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/bin", "/bin",
           "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/tmp", "--clearenv",
           "/usr/bin/python3.10", "-I", "-"]
    limit = lambda: resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    try:
        return subprocess.run(cmd, input=program, text=True, capture_output=True, timeout=timeout, preexec_fn=limit).returncode == 0
    except subprocess.TimeoutExpired:
        return False

def score_code(out, x):
    """HumanEval (check function) or MBPP (assert list)."""
    blocks = re.findall(r"```(?:python)?\n(.*?)(?:```|$)", out, re.S)
    body = blocks[0] if blocks else out
    if "tests" in x:
        return run_sandboxed("\n".join([body, x["setup"], *x["tests"]]) + "\n")
    if f"def {x['entry_point']}" not in body:
        return False
    header = "".join(l + "\n" for l in x["stub"].split("\n") if l.startswith(("from ", "import ")))
    return run_sandboxed(f"{header}{body}\n{x['test']}\ncheck({x['entry_point']})\n")

SCORE = {"math": score_math, "code": score_code, "knowledge": score_knowledge, "code_humaneval": score_code}
