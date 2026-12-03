"""Illustrative known-negation-error case. Selection rule is explicit."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from semrta.io import read_jsonl,save_json
from semrta.contracts import parse
from semrta.methods import METHODS
from semrta.uncertainty import MissingModel,select,compile_candidates
from semrta.simulation import run_episode
p=argparse.ArgumentParser()
p.add_argument("--data",required=True)
p.add_argument("--calibration",required=True)
p.add_argument("--output",required=True)
args=p.parse_args()
rows=read_jsonl(args.data)
cal=json.loads(Path(args.calibration).read_text())
model=MissingModel.from_dict(cal["model"])
def eligible(r):
    if not (r["split"]=="test" and r["family"]=="negation" and r["variant"]==0
            and r["generation_metadata"]["mode"]=="wrong"):
        return False
    selected,bottom,_=select(compile_candidates(r),model,cal)
    return not bottom and len(selected)>1 and any(c.to_dict()==r["truth"] for c in selected)
row=next(r for r in rows if eligible(r))
out=Path(args.output)
out.mkdir(parents=True,exist_ok=True)
fig,ax=plt.subplots(figsize=(6.8,3.8),constrained_layout=True)
x0,x1,y0,y1=row["world"]["zones"]["bay4"]
ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,facecolor="#f8d7da",edgecolor="#b34444",label="Forbidden bay 4"))
for name,color in [("semrta","#16788b"),("one_best","#b04a3c"),("no_meet","#7866a6")]:
    result,frames=run_episode(row,METHODS[name],model,cal,dt=.2,save_trace=True)
    xy=[row["world"]["start"]]+[[f["x"],f["y"]] for f in frames]
    ax.plot([p[0] for p in xy],[p[1] for p in xy],label=name,color=color,lw=2)
    save_json(out/f"illustrative_negation__{name}.json",{"schema_version":1,"id":row["id"],"method":name,
        "command":row["command"],"evidence_level":row["evidence_level"],"world":row["world"],"metrics":result,"frames":frames})
ax.scatter(*row["world"]["start"],marker="o",color="black",s=25)
ax.scatter(*row["world"]["stations"]["D"],marker="*",color="black",s=90)
ax.set(xlim=(0,10),ylim=(0,6),xlabel="x (m)",ylabel="y (m)",title="Illustrative controlled negation error")
ax.set_aspect("equal")
ax.legend(loc="upper left",fontsize=8)
fig.savefig(out/"trajectory.pdf")
fig.savefig(out/"trajectory.png",dpi=180)
save_json(out/"selection.json",{"id":row["id"],"selection_rule":"first test negation variant 0 with wrong top reading and intended contract retained in a multi-contract calibrated set; illustration only"})
