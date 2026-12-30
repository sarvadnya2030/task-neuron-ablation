"""Self-check: scoring, sandbox, split leakage, gold code passes its own tests."""
from common import *
assert score_math("so 1,200\nAnswer: 1,200", {"gold": "1200"}) and not score_math("Answer: 7", {"gold": "8"})
assert score_knowledge("The Eiffel Tower.", {"gold": ["Eiffel Tower"]}) and not score_knowledge("Paris", {"gold": ["Par"]})
assert run_sandboxed("print(1)") and not run_sandboxed("raise SystemExit(1)")
assert run_sandboxed("import os,socket\nassert not os.path.exists('/home') and not os.path.exists('/mnt')\ntry:\n socket.create_connection(('1.1.1.1',53),2); raise SystemExit(1)\nexcept OSError: pass")
cal, ev = splits()
C = {x["content"] for t in TASKS for x in cal[t]}
assert not C & {x["content"] for v in ev.values() for x in v}
gold = [score_code(x["response"], x) for x in ev["code_humaneval"]]
mb = [score_code(x["response"], x) for x in ev["code"]]
print(f"MBPP reference solutions passing: {sum(mb)}/{len(mb)}")
print("sizes", {k: len(v) for k, v in cal.items()}, {k: len(v) for k, v in ev.items()})
print(f"OK; HumanEval reference solutions passing in sandbox: {sum(gold)}/{len(gold)}")
