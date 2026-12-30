"""Planted effect must be detected; no effect must not."""
import numpy as np
from common import TASKS, EVAL_SETS
from report import analyse, verdicts, holm

assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
g = np.random.default_rng(0)
base = {s: g.normal(1, 0.3, 200) for s in EVAL_SETS}
def res(shift):
    return {"ablated": 10, "sets": {s: {"per_item": [{"id": i, "loss": float(v + shift.get(s, 0) + g.normal(0, 0.02))}
                                                    for i, v in enumerate(base[s])]} for s in EVAL_SETS}}
R = {"original": res({}), "selective_math_grad_x_act@0.01": res({"math": 0.2}), "selective_code_grad_x_act@0.01": res({})}
for t in ("math", "code"):
    for i in range(5): R[f"random_selective_{t}_grad_x_act_s{i}@0.01"] = res({})
v = {x["task"]: x for x in verdicts(analyse(R, "loss", None), {t: True for t in TASKS})}
assert v["math"]["success"] and not v["code"]["success"], v
print("OK report")
