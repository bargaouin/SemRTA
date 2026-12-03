import csv,json
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from semrta.io import read_jsonl
from semrta.reporting import write_csv
out=Path("results/sweeps")
summary=[]
for p in sorted(out.glob("k*_alpha*/episodes.jsonl")):
    rows=read_jsonl(p)
    ktext,atext=p.parent.name.split("_")
    groups=defaultdict(list)
    for r in rows:
        groups[r["group_id"]].append(r)
    cal=json.loads((p.parent/"calibration.json").read_text())
    summary.append({"k":int(ktext[1:]),"alpha":float(atext[5:]),"n_records":len(rows),"q":cal["q"],
        "failure":float(np.mean([r["unsafe"] for r in rows])),
        "safe_completion":float(np.mean([r["safe_completion"] for r in rows])),
        "asked":float(np.mean([r["asked"] for r in rows])),
        "group_coverage":float(np.mean([all(r["set_covered"] for r in rr) for rr in groups.values()]))})
if not summary:
    raise SystemExit("No sweep outputs found; run run_sweeps.py first")
write_csv(out/"summary.csv",summary)
fig,axes=plt.subplots(1,2,figsize=(7.5,3.0),constrained_layout=True)
for k in sorted({r["k"] for r in summary}):
    rr=sorted([r for r in summary if r["k"]==k],key=lambda r:r["alpha"])
    for ax,metric,label in [(axes[0],"failure","Intent/safety failure (%)"),(axes[1],"safe_completion","Safe completion (%)")]:
        ax.plot([r["alpha"] for r in rr],[100*r[metric] for r in rr],"o-",label=f"K={k}")
        ax.set(xlabel="Alpha",ylabel=label)
        ax.grid(alpha=.2)
axes[0].legend(fontsize=8)
fig.savefig(out/"sensitivity.pdf")
fig.savefig(out/"sensitivity.png",dpi=180)
