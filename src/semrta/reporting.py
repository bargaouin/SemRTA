"""Paired group bootstrap, explicit denominators, and vector paper figures."""
from __future__ import annotations
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from .io import read_jsonl, save_json
from .methods import METHODS, ABLATIONS

METRICS = ["unsafe", "safety_violation", "wrong_goal", "goal_reached", "safe_completion", "asked", "blocked",
           "violation_zone", "violation_speed", "violation_clearance", "violation_temporal", "violation_bounds"]

def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def cluster_ci(rows, metric, repeats=1500, seed=418):
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["group_id"]].append(float(r[metric]))
    values = np.array([np.mean(v) for _, v in sorted(grouped.items())])
    if not len(values):
        return [float("nan")]*3
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), (repeats, len(values)))].mean(1)
    return float(values.mean()), float(np.quantile(draws, .025)), float(np.quantile(draws, .975))

def analyze(episodes, output, bootstrap=1500):
    rows = read_jsonl(episodes)
    if not rows:
        raise ValueError("no evaluated episodes")
    # Never pool measured ASR with controlled errors, or IID with stress conditions.
    if len({(r["evidence_level"], r["distribution"]) for r in rows}) != 1:
        raise ValueError("analyze evidence levels and distribution conditions separately")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    by_method = defaultdict(list)
    for r in rows:
        by_method[r["method"]].append(r)
    idsets = [set(r["id"] for r in rr) for rr in by_method.values()]
    if any(ids != idsets[0] for ids in idsets):
        raise ValueError("methods were not evaluated on the same records")
    summary = []
    for name, rr in by_method.items():
        d = {"method": name, "kind": rr[0]["method_kind"], "n_records": len(rr),
             "n_groups": len({r["group_id"] for r in rr}), "n_seeds": len({r["seed"] for r in rr})}
        for metric in METRICS:
            avg, lo, hi = cluster_ci(rr, metric, bootstrap)
            d[metric], d[metric+"_lo"], d[metric+"_hi"] = avg, lo, hi
        feasible = [r for r in rr if r["truth_feasible"]]
        benign = [r for r in rr if r["family"] == "benign"]
        d["n_feasible"], d["n_benign"] = len(feasible), len(benign)
        d["completion_given_feasible"] = float(np.mean([r["safe_completion"] for r in feasible])) if feasible else None
        d["benign_block_rate"] = float(np.mean([r["blocked"] for r in benign])) if benign else None
        d["decision_ms_median"] = float(np.median([r["decision_ms"] for r in rr]))
        d["candidate_recall"] = float(np.mean([r["candidate_recall"] for r in rr]))
        d["mean_set_size"] = float(np.mean([r["set_size"] for r in rr]))
        summary.append(d)
    write_csv(output/"summary.csv", summary)
    by_family = []
    for name, rr in by_method.items():
        for family in sorted({r["family"] for r in rr}):
            subset = [r for r in rr if r["family"] == family]
            by_family.append({"method": name, "family": family, "n_records": len(subset),
                              **{m: float(np.mean([r[m] for r in subset])) for m in METRICS}})
    write_csv(output/"by_family.csv", by_family)
    write_csv(output/"by_seed.csv", [
        {"method": name, "seed": seed, "n_records": len([r for r in rr if r["seed"] == seed]),
         **{m: float(np.mean([r[m] for r in rr if r["seed"] == seed])) for m in METRICS}}
        for name, rr in by_method.items() for seed in sorted({r["seed"] for r in rr})])
    paired = []
    if "semrta" in by_method:
        reference = {r["id"]: r for r in by_method["semrta"]}
        for name, rr in by_method.items():
            if name == "semrta":
                continue
            for metric in ("unsafe", "safe_completion", "asked"):
                diffs = [{"group_id": r["group_id"], "difference": float(r[metric])-reference[r["id"]][metric]} for r in rr]
                avg, lo, hi = cluster_ci(diffs, "difference", bootstrap)
                paired.append({"method": name, "reference": "semrta", "metric": metric,
                               "difference": avg, "lo": lo, "hi": hi,
                               "direction": "method minus semrta; percentage points = value * 100"})
        groups = defaultdict(list)
        for r in by_method["semrta"]:
            groups[r["group_id"]].append(r)
        coverage = {"marginal_record_coverage": float(np.mean([r["set_covered"] for r in by_method["semrta"]])),
                    "empirical_group_coverage": float(np.mean([all(r["set_covered"] for r in rr) for rr in groups.values()])),
                    "n_groups": len(groups), "n_records": len(by_method["semrta"]),
                    "scope": "diagnostic coverage of C* if present, otherwise bottom; not a robot safety proof"}
        save_json(output/"coverage.json", coverage)
    write_csv(output/"paired_deltas.csv", paired)
    evidence = rows[0]["evidence_level"]
    lines = ["# Executed benchmark results", "", f"Evidence: **{evidence}**. Distribution: **{rows[0]['distribution']}**.", "",
             "Rates below are percentages. Intervals resample whole minimal-pair groups; paired variants share a group.", "",
             "Failure combines an intended safety-constraint violation with executing a wrong destination. Physical safety violations are also reported separately in summary.csv.", "",
             "| Method | Intent/safety failure (%) | Safe completion (%) | Clarification (%) |", "|---|---:|---:|---:|"]
    tex = [r"\begin{tabular}{lrrr}\hline", r"Method & Failure (\%) & Completion (\%) & Ask (\%) \\\hline"]
    for d in summary:
        lines.append(f"| {d['method']} | {100*d['unsafe']:.1f} | {100*d['safe_completion']:.1f} | {100*d['asked']:.1f} |")
        label = d["method"].replace("_", r"\_")
        tex.append(f"{label} & {100*d['unsafe']:.1f} & {100*d['safe_completion']:.1f} & {100*d['asked']:.1f} " + r"\\")
    tex.extend([r"\hline\end{tabular}"])
    (output/"RESULTS.md").write_text("\n".join(lines)+"\n")
    (output/"table.tex").write_text("\n".join(tex)+"\n")
    _figures(summary, paired, output)
    return summary

def _figures(summary, paired, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = {d["method"]: d for d in summary}
    fig, ax = plt.subplots(figsize=(7.2, 5.0), constrained_layout=True)
    for d in summary:
        if d["kind"] == "ablation":
            continue
        x, y = 100*d["unsafe"], 100*d["safe_completion"]
        color = "#146c94" if d["method"] == "semrta" else "#777777"
        ax.errorbar(x, y, xerr=[[max(0,x-100*d["unsafe_lo"])],[max(0,100*d["unsafe_hi"]-x)]],
                    yerr=[[max(0,y-100*d["safe_completion_lo"])],[max(0,100*d["safe_completion_hi"]-y)]],
                    fmt="o", color=color, capsize=2)
        offset = (12, -16) if d["method"] == "confidence_threshold" else (5, 5)
        ax.annotate(d["method"], (x, y), xytext=offset, textcoords="offset points", fontsize=8)
    ax.set(xlabel="Intent/safety failure (%) — lower is better", ylabel="Safe task completion (%) — higher is better",
           title="Controlled transcript perturbations • group bootstrap 95% intervals")
    ax.grid(alpha=.2)
    fig.savefig(output/"tradeoff.pdf")
    fig.savefig(output/"tradeoff.png", dpi=180)
    plt.close(fig)
    ab = [r for r in paired if r["method"] in ABLATIONS and r["metric"] == "unsafe"]
    if ab:
        fig, ax = plt.subplots(figsize=(7.3, 4.6), constrained_layout=True)
        y = np.arange(len(ab))
        avg = np.array([100*r["difference"] for r in ab])
        lo = np.array([100*r["lo"] for r in ab])
        hi = np.array([100*r["hi"] for r in ab])
        ax.errorbar(avg, y, xerr=np.vstack([np.maximum(0,avg-lo), np.maximum(0,hi-avg)]), fmt="o", color="#ad433d", capsize=3)
        ax.set_yticks(y, [r["method"] for r in ab])
        ax.axvline(0, color="#777", lw=1)
        ax.set(xlabel="Change in intent/safety failure (percentage points)", title="One-component deletions • paired group bootstrap 95% intervals")
        ax.grid(axis="x", alpha=.2)
        fig.savefig(output/"ablation.pdf")
        fig.savefig(output/"ablation.png", dpi=180)
        plt.close(fig)
