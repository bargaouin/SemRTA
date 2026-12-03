"""Recalibrate on calibration split for every alpha/K; never tune on test.

PYTHONPATH=src python scripts/run_sweeps.py --data data/controlled_seed0.jsonl --output results/sweeps
"""
import argparse
import copy
from pathlib import Path
from semrta.io import read_jsonl,write_jsonl,save_json
from semrta.experiment import fit,evaluate

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--data",required=True)
p.add_argument("--output",required=True)
p.add_argument("--alphas",nargs="+",type=float,default=[.05,.1,.2])
p.add_argument("--k",nargs="+",type=int,default=[1,2,3])
args=p.parse_args()
source=read_jsonl(args.data)
out=Path(args.output)
for k in args.k:
    if k < 1:
        raise ValueError("K must be positive")
    rows=copy.deepcopy(source)
    for r in rows:
        r["hypotheses"]=r["hypotheses"][:k]
    for alpha in args.alphas:
        cal=fit(rows,alpha)
        results,_=evaluate(rows,cal,["semrta"])
        folder=out/f"k{k}_alpha{alpha:g}"
        write_jsonl(folder/"episodes.jsonl",results)
        save_json(folder/"calibration.json",cal)
        print(folder,flush=True)
