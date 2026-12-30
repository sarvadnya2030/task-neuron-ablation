"""Interactive diagram of the experiment, built only from result files. python viz.py -> results/viz.html"""
import glob, json, os
from common import ROOT, TASKS
from report import analyse

R = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f"{ROOT}/results/ablation_loss/*.json")}
sets = json.load(open(f"{ROOT}/results/importance.json"))["sets"]
data, levels = {}, []
for l in ("0.005", "0.01", "0.02", "0.05", "0.1", "0.25"):
    sub = {k: v for k, v in R.items() if k == "original" or k.endswith("@" + l)}
    need = {f"{p}selective_{t}_grad_x_act{s}@{l}" for t in TASKS for p, s in [("", "")] + [("random_", f"_s{i}") for i in range(5)]}
    if not need <= set(sub): continue  # only levels with every seed finished
    levels.append(l)
    for r in analyse(sub, "loss", None):
        for t in TASKS:
            if r["set"] == f"selective_{t}_grad_x_act" and r["eval"] in TASKS:
                d = data.setdefault(f"{t}@{l}", {"n": r["ablated"], "layers": sets[f"selective_{t}_grad_x_act@{l}"]["per_layer"], "bars": {}})
                d["bars"][r["eval"]] = [round(r["damage"], 3), round(r["random_damage"], 3)]

page = """<!DOCTYPE html><meta charset="utf-8"><title>Task-neuron ablation</title>
<style>
body{margin:0;background:#0b0e14;color:#e6e6e6;font:15px system-ui,sans-serif;padding:24px;max-width:1100px;margin:auto}
h1{font-size:22px;margin:0 0 4px}.dim{color:#8a93a6}button{background:#161b26;color:#e6e6e6;border:1px solid #2a3142;border-radius:6px;padding:7px 14px;cursor:pointer}
button.on{border-color:var(--c);color:var(--c)}.row{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0}
#say{font-size:18px;min-height:52px;margin:14px 0 6px}svg{width:100%;background:#10141d;border-radius:10px;display:block;margin-bottom:12px}
circle{transition:fill .25s,opacity .25s}rect.bar{transition:width .3s}text{fill:#e6e6e6;font:13px system-ui}
</style>
<h1>Which parts of the model does each task need?</h1>
<div class="dim">Qwen3-0.6B: 28 layers x 3072 MLP channels. Interim results: teacher-forced loss only, not accuracy.</div>
<div class="row" id="tasks"></div><div class="row" id="sizes"></div>
<div class="row" id="steps"></div><div id="say"></div>
<svg id="grid" viewBox="0 0 1060 420"></svg>
<svg id="bars" viewBox="0 0 1060 250"></svg>
<div class="dim">One dot is 96 channels; a faint dot is only part filled. Counts per layer are real (hover to see), positions inside a layer are illustrative.</div>
<script>
const D=__DATA__, L=__LEVELS__, T=["math","code","knowledge"], C={math:"#5ad1ff",code:"#8cff66",knowledge:"#ffb454"};
const STEPS=["Model","Select","Switch off","Random control"];
let task="math",level=L[0],step=0,timer;
const $=id=>document.getElementById(id), el=(p,n,a,t)=>{const e=document.createElementNS("http://www.w3.org/2000/svg",n);for(const k in a)e.setAttribute(k,a[k]);if(t!=null)e.textContent=t;p.appendChild(e);return e};
const order=(seed)=>[...Array(32).keys()].sort((a,b)=>Math.sin(seed*97+a*13.7)-Math.sin(seed*97+b*13.7));
const dots=[];
for(let l=0;l<28;l++){const x=30+l*36.5;el($("grid"),"text",{x:x+6,y:412,"text-anchor":"middle"},l);dots.push([...Array(32).keys()].map(i=>el($("grid"),"circle",{cx:x+(i%2)*13,cy:16+Math.floor(i/2)*23.5,r:5})))}
function play(){clearInterval(timer);step=0;draw();timer=setInterval(()=>{if(++step>=3)clearInterval(timer);draw()},900)}
function buttons(id,items,cur,label,set){$(id).innerHTML="";items.forEach(v=>{const b=document.createElement("button");b.textContent=label(v);b.style.setProperty("--c",C[task]);if(v===cur)b.className="on";b.onclick=()=>{clearInterval(timer);set(v)};$(id).appendChild(b)})}
function draw(){
 const d=D[task+"@"+level];
 buttons("tasks",T,task,v=>v,v=>{task=v;play()});
 buttons("sizes",L,level,v=>+(v*100).toFixed(1)+"% of channels",v=>{level=v;play()});
 buttons("steps",[0,1,2,3],step,v=>(v+1)+". "+STEPS[v],v=>{step=v;draw()});
 const pb=document.createElement("button");pb.textContent="\u25b6 Replay";pb.onclick=play;$("steps").appendChild(pb);
 $("say").textContent=[
  "The model: 28 layers, each holding thousands of small channels.",
  `On practice questions, ${d.n} channels mattered more for ${task} than for other tasks.`,
  `Zero those ${d.n} channels and test all three tasks on new questions.`,
  `Fair comparison: zero ${d.n} random channels instead, same layers and similar activity.`][step];
 dots.forEach((col,l)=>{
  const k=d.layers[l]/96, pick=order(step===3?l+50:l);
  col.forEach((c,i)=>{const f=Math.min(1,Math.max(0,k-pick.indexOf(i))), hit=step>0&&f>0;
   c.setAttribute("fill",!hit?"#2b3447":step===1?C[task]:step===2?"#10141d":"#9aa3b5");
   c.setAttribute("opacity",hit?Math.max(.35,f):1);
   c.setAttribute("stroke",hit&&step===2?C[task]:"none");
   c.innerHTML="<title>layer "+l+": "+d.layers[l]+" of 3072 channels selected</title>";});
 });
 const s=$("bars");s.innerHTML="";
 el(s,"text",{x:20,y:24},"Increase in loss (longer = more damage). Solid: selected channels. Grey: random channels.");
 const max=Math.max(...Object.values(D).flatMap(v=>Object.values(v.bars).flat()));
 T.forEach((t,i)=>{const y=45+i*66,[a,b]=d.bars[t];
  el(s,"text",{x:20,y:y+26},t+(t===task?" (own task)":""));
  [[a,C[task],0],[b,"#6b7489",24]].forEach(([v,col,dy])=>{const w=Math.max(0,v)/max*760,show=step>=(dy?3:2);
   el(s,"rect",{class:"bar",x:190,y:y+dy,width:show?Math.max(w,2):0,height:20,rx:3,fill:col});
   if(show)el(s,"text",{x:198+w,y:y+dy+15},(v>=0?"+":"")+v.toFixed(2));});
 });
}
play();
</script>"""
html = page.replace("__DATA__", json.dumps(data)).replace("__LEVELS__", json.dumps(levels))
open(f"{ROOT}/results/viz.html", "w").write(html)
assert levels and all(len(d["bars"]) == 3 and sum(d["layers"]) == d["n"] for d in data.values())
print("levels:", levels)
