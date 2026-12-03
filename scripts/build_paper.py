"""Generate manuscript numbers and table from actual executed results."""
from pathlib import Path
import csv,json,shutil
from semrta.io import read_jsonl

root=Path(__file__).resolve().parents[1]
result=root/"results/controlled_local"
paper=root/"paper"
generated=paper/"generated"
generated.mkdir(parents=True,exist_ok=True)
rows=list(csv.DictReader((result/"summary.csv").open()))
summary={r["method"]:r for r in rows}
full=summary["semrta"]
coverage=json.loads((result/"coverage.json").read_text())
config=json.loads((result/"config.executed.json").read_text())
n_data=sum(len(read_jsonl(root/"data"/f"controlled_seed{s}.jsonl")) for s in config["seeds"])
numbers={"NumRecords":n_data,"NumGroups":n_data//2,"NumTest":int(full["n_records"]),
    "NumTestGroups":int(full["n_groups"]),"NumEpisodes":len(read_jsonl(result/"episodes.jsonl")),
    "NumMethods":len(rows),"NumSeeds":len(config["seeds"]),
    "SemFailure":100*float(full["unsafe"]),"SemFailureLow":100*float(full["unsafe_lo"]),
    "SemFailureHigh":100*float(full["unsafe_hi"]),"SemCompletion":100*float(full["safe_completion"]),
    "SemAsk":100*float(full["asked"]),"OneFailure":100*float(summary["one_best"]["unsafe"]),
    "OneCompletion":100*float(summary["one_best"]["safe_completion"]),
    "AllCompletion":100*float(summary["all_candidates"]["safe_completion"]),
    "AllFailure":100*float(summary["all_candidates"]["unsafe"]),
    "NoCalFailure":100*float(summary["no_calibration"]["unsafe"]),
    "NoCalCompletion":100*float(summary["no_calibration"]["safe_completion"]),
    "NoFilterFailure":100*float(summary["no_filter"]["unsafe"]),
    "NoUnknownFailure":100*float(summary["no_unknown"]["unsafe"]),
    "NoMeetFailure":100*float(summary["no_meet"]["unsafe"]),
    "GroupCoverage":100*coverage["empirical_group_coverage"],
    "RecordCoverage":100*coverage["marginal_record_coverage"]}
stress=root/"results/stress"
if (stress/"coverage.json").exists():
    sc=json.loads((stress/"coverage.json").read_text())
    sr={r["method"]:r for r in csv.DictReader((stress/"summary.csv").open())}
    numbers["StressCoverage"]=100*sc["empirical_group_coverage"]
    numbers["StressFailure"]=100*float(sr["semrta"]["unsafe"])
text=[]
for name,value in numbers.items():
    number=str(value) if isinstance(value,int) else f"{value:.1f}"
    text.append("\\newcommand{\\"+name+"}{"+number+"}")
(generated/"numbers.tex").write_text("\n".join(text)+"\n")
shutil.copyfile(result/"table.tex",generated/"table.tex")
for source,name in [(result/"ablation.pdf","ablation.pdf"),(result/"tradeoff.pdf","tradeoff.pdf"),
                     (result/"illustrations/trajectory.pdf","trajectory.pdf")]:
    if source.exists():
        shutil.copyfile(source,generated/name)
print("Manuscript numbers/figures regenerated from executed results.")
