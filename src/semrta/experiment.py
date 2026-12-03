from __future__ import annotations
import csv
import json
import platform
import subprocess
import sys
from pathlib import Path
from collections import defaultdict
import importlib.metadata
from .dataset import generate
from .io import read_jsonl, write_jsonl, save_json, digest
from .uncertainty import MissingModel, calibrate
from .simulation import run_episode
from .methods import METHODS, component_matrix

def validate_dataset(rows):
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate record IDs")
    membership = defaultdict(set)
    for r in rows:
        membership[r["group_id"]].add(r["split"])
        if r["split"] not in {"train", "calibration", "test"}:
            raise ValueError("unknown split")
        if r["evidence_level"] not in {"controlled_transcript", "tts_real_asr", "human_real_asr"}:
            raise ValueError("unknown evidence level")
    if any(len(v) != 1 for v in membership.values()):
        raise ValueError("a group crosses train/calibration/test splits")

def fit(rows, alpha=.1):
    validate_dataset(rows)
    model = MissingModel.fit([r for r in rows if r["split"] == "train"])
    return calibrate([r for r in rows if r["split"] == "calibration"], model, alpha)

def evaluate(rows, calibration, methods, dt=.2, horizon=24., trace_ids=()):
    model = MissingModel.from_dict(calibration["model"])
    results, traces = [], {}
    for row in rows:
        if row["split"] != "test":
            continue
        for method in methods:
            result, trajectory = run_episode(row, METHODS[method], model, calibration, dt, horizon, row["id"] in trace_ids)
            results.append(result)
            if trajectory:
                traces[f"{row['id']}__{method}"] = {"schema_version": 1, "id": row["id"], "method": method,
                    "command": row["command"], "evidence_level": row["evidence_level"], "world": row["world"],
                    "metrics": result, "frames": trajectory}
    return results, traces

def environment_record(stage="unspecified", device="unspecified"):
    versions = {}
    for name in ("numpy", "matplotlib", "scipy", "torch", "faster-whisper", "ctranslate2", "kokoro", "transformers"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": sys.version, "platform": platform.platform(), "packages": versions,
            "argv": sys.argv, "stage": stage, "requested_device": device}

def suite(config, root=Path(".")):
    root = Path(root)
    methods = config.get("methods", list(METHODS))
    if any(m not in METHODS for m in methods):
        raise ValueError("unknown method")
    output = root/config.get("output", "results/local")
    output.mkdir(parents=True, exist_ok=True)
    save_json(output/"config.executed.json", config)
    save_json(output/"environment.json", environment_record("controlled_simulation", "cpu"))
    all_results = []
    for seed in config["seeds"]:
        path = root/"data"/f"controlled_seed{seed}.jsonl"
        rows = generate(path, config["n_groups"], seed)
        artifact = fit(rows, config.get("alpha", .1))
        save_json(output/f"calibration_seed{seed}.json", artifact)
        trace_ids = [next(r["id"] for r in rows if r["split"] == "test" and r["family"] == family)
                     for family in ("negation", "entity", "speed")
                     if any(r["split"] == "test" and r["family"] == family for r in rows)] if seed == config["seeds"][0] else []
        results, traces = evaluate(rows, artifact, methods, config.get("dt", .2), config.get("horizon", 24.), trace_ids)
        write_jsonl(output/f"episodes_seed{seed}.jsonl", results)
        for name, trace in traces.items():
            save_json(output/"traces"/(name+".json"), trace)
        all_results.extend(results)
        print(f"seed={seed} test_records={len(results)//len(methods)} episodes={len(results)} calibration_q={artifact['q']}", flush=True)
    write_jsonl(output/"episodes.jsonl", all_results)
    matrix = component_matrix()
    with (output/"components.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(matrix[0]))
        writer.writeheader()
        writer.writerows(matrix)
    save_json(output/"provenance.json", {"datasets": [{"path": str(root/"data"/f"controlled_seed{s}.jsonl"),
               "sha256": digest(root/"data"/f"controlled_seed{s}.jsonl")} for s in config["seeds"]],
               "evidence_level": "controlled_transcript", "real_asr_run": False,
               "unity_executed": False, "n_episodes": len(all_results)})
    return output
