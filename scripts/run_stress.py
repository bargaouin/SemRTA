import argparse,json
from pathlib import Path
from semrta.dataset import generate
from semrta.io import write_jsonl,save_json
from semrta.experiment import evaluate
from semrta.reporting import analyze
p=argparse.ArgumentParser(description="Evaluate a fixed fitted/calibrated model under a separate shifted generator")
p.add_argument("--calibration",default="results/controlled_local/calibration_seed10.json")
p.add_argument("--output",default="results/stress")
p.add_argument("--seed",type=int,default=90)
p.add_argument("--groups",type=int,default=64)
args=p.parse_args()
rows=generate(f"data/controlled_stress_seed{args.seed}.jsonl",args.groups,args.seed,True)
cal=json.loads(Path(args.calibration).read_text())
result,_=evaluate(rows,cal,["semrta","one_best","all_candidates"])
out=Path(args.output)
write_jsonl(out/"episodes.jsonl",result)
save_json(out/"protocol.json",{"reference_calibration":args.calibration,"stress_seed":args.seed,
    "stress_groups":args.groups,"refit_on_stress":False})
analyze(out/"episodes.jsonl",out)
