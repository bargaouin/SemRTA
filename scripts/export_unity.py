import argparse,json
from pathlib import Path
from semrta.io import read_jsonl,save_json
from semrta.methods import METHODS
from semrta.uncertainty import MissingModel
from semrta.simulation import run_episode
p=argparse.ArgumentParser(description="Export one test episode for Unity virtual-marker replay")
p.add_argument("--data",required=True)
p.add_argument("--calibration",required=True)
p.add_argument("--id",required=True)
p.add_argument("--method",choices=list(METHODS),default="semrta")
p.add_argument("--output",required=True)
args=p.parse_args()
row=next((r for r in read_jsonl(args.data) if r["id"]==args.id),None)
if row is None or row["split"]!="test":
    raise SystemExit("Choose an existing test record ID")
cal=json.loads(Path(args.calibration).read_text())
result,frames=run_episode(row,METHODS[args.method],MissingModel.from_dict(cal["model"]),cal,save_trace=True)
save_json(args.output,{"schema_version":1,"id":row["id"],"method":args.method,"command":row["command"],
    "evidence_level":row["evidence_level"],"world":row["world"],"metrics":result,"frames":frames})
print(args.output)
