"""One-picture explanation from results/viz.html's data (math set, smallest level). python story.py -> results/story.html"""
import json, re
from common import ROOT
ALL = json.loads(re.search(r"const D=(\{.*?\}), L=", open(f"{ROOT}/results/viz.html").read()).group(1))
def card(title, off, colour, damage):
    lights = "".join(f'<i style="background:{colour if i in off else "#ffd84d"};opacity:{.35 if i in off else 1}"></i>' for i in range(40))
    bars = "".join(f'<p>{name}<span><b style="width:{max(v,0)/2.1*100:.0f}%"></b></span><em>{word}</em></p>' for name, v, word in damage)
    return f"<div class=c><h2>{title}</h2><div class=g>{lights}</div><h3>How much worse?</h3>{bars}</div>"
words = lambda v: "a lot worse" if v > .3 else "about the same"
html = """<!DOCTYPE html><meta charset=utf-8><title>The idea in one picture</title><style>
body{background:#0b0e14;color:#eee;font:18px system-ui;text-align:center;margin:24px}.w{display:flex;gap:18px;justify-content:center}
.c{background:#141925;border-radius:14px;padding:18px;width:300px}h2{font-size:20px;min-height:52px}h3{font-size:15px;color:#9aa3b5}
.g{display:grid;grid-template-columns:repeat(8,1fr);gap:8px}i{aspect-ratio:1;border-radius:50%}
p{display:flex;align-items:center;gap:8px;margin:8px 0}p{text-align:left}p span{flex:1;height:18px;background:#232a3a;border-radius:4px}p b{display:block;height:100%;background:#ff5a46;border-radius:4px;min-width:3px}em{font-size:13px;width:92px;color:#cbd2e0}
p{font-size:16px}</style><h1>Does each skill have its own switches?</h1>"""
for t, label, col, picks in (("math", "maths", "#5ad1ff", {3, 12, 17, 30, 38}), ("code", "code", "#8cff66", {1, 14, 19, 26, 35}), ("knowledge", "trivia", "#ffb454", {5, 10, 23, 28, 32})):
    D = ALL[t + "@0.005"]["bars"]
    rows = lambda i: [(n, D[k][i], "a lot worse" if D[k][i] > .3 else "about the same") for n, k in (("Maths", "math"), ("Code", "code"), ("Trivia", "knowledge"))]
    html += f"<h2 style='color:{col}'>{label.title()}</h2><div class=w>" + \
        card("1. Normal model<br>all switches on", set(), "", [(n, 0, "normal") for n in ("Maths", "Code", "Trivia")]) + \
        card(f"2. Turn off the<br>{label} switches", picks, col, rows(0)) + \
        card("3. Turn off the same number of<br>random switches", {6, 9, 21, 27, 33}, "#9aa3b5", rows(1)) + "</div>"
html += "<h2>Each set of switches mostly hurts its own skill.</h2><small>Switch pictures are sketches; bars are real results (430 of 86,016 channels). Measures how unsure the model is, not yet how many answers it gets wrong.</small>"
open(f"{ROOT}/results/story_all.html", "w").write(html)
