"""Fresh-group evaluation using the unchanged v2 parser and corrected baselines."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import copy
import csv
from dataclasses import replace
import fcntl
import json
from pathlib import Path
import re
import subprocess
import sys

from semrta.dataset import generate
from semrta.experiment import environment_record, fit, validate_dataset
from semrta.io import digest, read_jsonl, save_json, write_jsonl
from semrta.methods import METHODS, ABLATIONS
from semrta.parser_v2 import SYSTEM_PROMPT_V2, atomic_json, sha_text
from semrta.reporting import analyze, METRICS, write_csv
from semrta.simulation import run_episode
from semrta.uncertainty import MissingModel


ALIASES = {"one_best": "pooled_map_filtered", "top1_unfiltered": "pooled_map_unfiltered"}
TOP1 = {"asr_top1_filtered": "one_best", "asr_top1_unfiltered": "top1_unfiltered"}


def comparison_methods():
    result = {ALIASES.get(name, name): replace(method, name=ALIASES.get(name, name))
              for name, method in METHODS.items()}
    result.update({name: replace(METHODS[old], name=name) for name, old in TOP1.items()})
    return result


def input_for_method(row, name):
    if name not in TOP1:
        return row
    first = copy.deepcopy(row)
    first["hypotheses"] = first["hypotheses"][:1]
    return first


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def load_context(root, config_path):
    root = Path(root).resolve()
    config_path = root / config_path
    config = json.loads(config_path.read_text())
    if 900 in config["seeds"] or len(set(config["seeds"])) != len(config["seeds"]):
        raise ValueError("fresh seeds must be unique and exclude the development seed 900")
    if config["prompt_sha256"] != sha_text(SYSTEM_PROMPT_V2):
        raise ValueError("v2 prompt changed")
    if config["methods"] != list(comparison_methods()):
        raise ValueError("comparison definitions changed")
    for relative, expected in config["source_sha256"].items():
        if digest(root / relative) != expected:
            raise ValueError(f"Frozen source differs: {relative}. Retain it; do not silently change this study.")
    target = Path(config["output"])
    if target.is_absolute() or ".." in target.parts:
        raise ValueError("study output must be a relative project path")
    study = root / target
    study.mkdir(parents=True, exist_ok=True)
    signature = {"config_sha256": digest(config_path), "source_sha256": config["source_sha256"]}
    with locked(study / ".freeze.lock"):
        freeze_path = study / "FROZEN_PROTOCOL.json"
        if freeze_path.exists():
            if json.loads(freeze_path.read_text())["signature"] != signature:
                raise ValueError("study directory belongs to a different protocol")
        else:
            atomic_json(freeze_path, {"signature": signature, "config": config,
                "created_before_fresh_inference": True, "pilot_is_development": True,
                "note": "Freeze record, not an external preregistration or proof of no prior inspection."})
    return root, study, config, signature


def runtime_check(study, stage):
    environment = environment_record(stage, "cuda" if stage == "speech" else "cpu")
    with locked(study / ".runtime.lock"):
        path = study / "RUNTIME.json"
        relevant = {k: environment["packages"][k] for k in
                    ("numpy", "torch", "transformers", "kokoro", "faster-whisper", "ctranslate2")}
        if path.exists():
            if json.loads(path.read_text())["packages"] != relevant:
                raise ValueError("package versions changed during the frozen study")
        else:
            atomic_json(path, {"packages": relevant, "environment": environment})
    return environment


def seed_paths(study, config, index):
    if not 0 <= index < len(config["seeds"]):
        raise ValueError("array index outside frozen seed list")
    seed = config["seeds"][index]
    return seed, {"source": study / f"data/speech_source_seed{seed}.jsonl",
        "audio": study / f"data/audio_seed{seed}",
        "asr": study / f"data/measured_asr_seed{seed}.jsonl",
        "parsed": study / f"data/llm_v2_asr_seed{seed}.jsonl",
        "cache": study / f"data/parser_v2_cache_seed{seed}.json",
        "output": study / f"results/seed{seed}"}


def resolve_asr_snapshot(study, config):
    from faster_whisper.utils import download_model
    with locked(study / ".asr-model.lock"):
        path = study / "ASR_MODEL.json"
        if path.exists():
            state = json.loads(path.read_text())
        else:
            try:
                snapshot = Path(download_model(config["asr_model"], local_files_only=True))
            except OSError:
                snapshot = Path(download_model(config["asr_model"]))
            names = ("model.bin", "config.json", "tokenizer.json", "preprocessor_config.json", "vocabulary.json", "vocabulary.txt")
            hashes = {name: digest(snapshot / name) for name in names if (snapshot / name).is_file()}
            if not {"model.bin", "config.json", "tokenizer.json"} <= set(hashes):
                raise ValueError("ASR snapshot is incomplete")
            state = {"model": config["asr_model"], "snapshot": str(snapshot.resolve()),
                     "resolved_revision": snapshot.name if re.fullmatch(r"[0-9a-f]{40}", snapshot.name) else None,
                     "sha256": hashes}
            atomic_json(path, state)
        snapshot = Path(state["snapshot"])
        if state["model"] != config["asr_model"] or any(digest(snapshot / name) != h for name, h in state["sha256"].items()):
            raise ValueError("frozen ASR snapshot changed")
    return snapshot


def run(root, *args):
    print("Running:", " ".join(map(str, args)), flush=True)
    subprocess.run([sys.executable, *map(str, args)], cwd=root, check=True)


def source_rows(path, config, seed):
    if not path.exists():
        generate(path, config["groups_per_seed"], seed)
    rows = read_jsonl(path)
    validate_dataset(rows)
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    if manifest["sha256"] != digest(path) or manifest["n_groups"] != config["groups_per_seed"] or manifest["seed"] != seed:
        raise ValueError("source cache does not match the fresh protocol")
    if len(rows) != 2 * config["groups_per_seed"] or {r["seed"] for r in rows} != {seed}:
        raise ValueError("unexpected source records")
    return rows


def speech(root, study, config, signature, index):
    environment = runtime_check(study, "speech")
    seed, paths = seed_paths(study, config, index)
    paths["output"].mkdir(parents=True, exist_ok=True)
    with locked(paths["output"] / ".speech.lock"):
        completed = paths["output"] / "SPEECH_COMPLETE.json"
        if completed.exists():
            state = json.loads(completed.read_text())
            if state["signature"] != signature or any(digest(study / name) != h for name, h in state["sha256"].items()):
                raise ValueError("completed speech outputs changed")
            print(f"seed {seed}: completed speech hashes match; reusing predictions", flush=True)
            return
        source_rows(paths["source"], config, seed)
        snapshot = resolve_asr_snapshot(study, config)
        run(root, "-m", "semrta.speech", "synth", "--data", paths["source"], "--output", paths["audio"],
            "--voices", *config["voices"], "--snr", *config["snr_db"], "--noise", config["noise"])
        run(root, "-m", "semrta.speech", "asr", "--data", paths["source"],
            "--manifest", paths["audio"] / "audio_manifest.jsonl", "--output", paths["asr"],
            "--model", snapshot, "--beam", config["beam"], "--nbest", config["nbest"],
            "--device", "cuda", "--compute-type", "float16", "--resume")
        run(root, "-m", "semrta.parser_v2", "--input", paths["asr"], "--output", paths["parsed"],
            "--cache", paths["cache"], "--model", config["llm_model"], "--revision", config["llm_revision"], "--resume")
        files = [paths["source"], paths["audio"] / "audio_manifest.jsonl", paths["asr"], paths["parsed"],
                 paths["parsed"].with_suffix(".run.json")]
        atomic_json(completed, {"signature": signature, "seed": seed, "environment": environment,
                    "sha256": {str(p.relative_to(study)): digest(p) for p in files}})
        print(f"seed {seed}: speech and unchanged v2 extraction complete", flush=True)


def validate_predictions(rows, config, seed):
    validate_dataset(rows)
    expected_count = config["groups_per_seed"] * 2 * len(config["voices"]) * len(config["snr_db"])
    if len(rows) != expected_count or {r["seed"] for r in rows} != {seed}:
        raise ValueError("unexpected number or seed of fresh recordings")
    variants = defaultdict(set)
    for r in rows:
        if r["evidence_level"] != "tts_real_asr" or r["generation_metadata"]["distribution"] != "tts_noise":
            raise ValueError("primary evidence must be measured ASR on TTS with noise")
        if r["parser"]["prompt_sha256"] != config["prompt_sha256"] or r["parser"]["revision"] != config["llm_revision"]:
            raise ValueError("parser prompt or model revision changed")
        hs = r["hypotheses"]
        if len(hs) != config["nbest"] or any(a["score"] < b["score"] for a, b in zip(hs, hs[1:])):
            raise ValueError("N-best hypotheses must retain decoder ranking")
        variants[r["group_id"]].add((r["variant"], r["audio"]["voice"], r["audio"]["snr_db"]))
    expected = {(side, voice, float(snr)) for side in (0, 1) for voice in config["voices"] for snr in config["snr_db"]}
    if len(variants) != config["groups_per_seed"] or any(v != expected for v in variants.values()):
        raise ValueError("groups do not have complete paired voice/SNR conditions")


def validate_episode_pairs(episodes, test, method_names):
    expected = {(r["id"], name) for r in test for name in method_names}
    pairs = [(r["id"], r["method"]) for r in episodes]
    if len(pairs) != len(set(pairs)) or not set(pairs) <= expected:
        raise ValueError("duplicate or unexpected episode checkpoint")
    return set(pairs), expected


def make_figures(summary, paired, output, records, groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    names = {r["method"]: r for r in summary}
    keys = ["semrta", "pooled_map_filtered", "asr_top1_filtered", "confidence_threshold", "all_candidates"]
    labels = ["SemRTA", "Pooled semantic MAP", "ASR top-1 + filter", "Pooled confidence", "All candidates"]
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), constrained_layout=True)
    for ax, metric, label in zip(axes, ("safe_completion", "unsafe"), ("Safe completion (%)", "Intent/safety failure (%)")):
        value = np.array([100*names[k][metric] for k in keys])
        lo = np.array([100*names[k][metric+"_lo"] for k in keys])
        hi = np.array([100*names[k][metric+"_hi"] for k in keys])
        y = np.arange(len(keys))
        ax.barh(y, value, color=["#146c94"]+["#8a9ba6"]*4)
        ax.errorbar(value, y, xerr=[np.maximum(0, value-lo), np.maximum(0, hi-value)], fmt="none", color="#26343e", capsize=2)
        ax.set_yticks(y, labels); ax.invert_yaxis(); ax.set_xlabel(label); ax.grid(axis="x", alpha=.15)
        right = 110 if metric == "safe_completion" else max(4, 1.3*float(hi.max()))
        ax.set_xlim(0, right)
        for pos, v in enumerate(value):
            ax.text(max(v, hi[pos])+.015*right, pos, f"{v:.1f}", va="center", fontsize=9)
    fig.suptitle(f"Fresh TTS + measured ASR: {records:,} test recordings, {groups} groups")
    for ext in ("png", "pdf"): fig.savefig(output/f"baseline_comparison.{ext}", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    for ax, metric, label in zip(axes, ("unsafe", "safe_completion"), ("Failure change (percentage points)", "Completion change (percentage points)")):
        rr = [r for r in paired if r["method"] in ABLATIONS and r["metric"] == metric]
        value = np.array([100*float(r["difference"]) for r in rr])
        lo = np.array([100*float(r["lo"]) for r in rr]); hi = np.array([100*float(r["hi"]) for r in rr])
        ax.errorbar(value, range(len(rr)), xerr=[np.maximum(0, value-lo), np.maximum(0, hi-value)], fmt="o", capsize=3, color="#a44c40")
        ax.set_yticks(range(len(rr)), [r["method"] for r in rr]); ax.invert_yaxis()
        ax.axvline(0, color="#777", lw=1); ax.set_xlabel(label); ax.grid(axis="x", alpha=.15)
    fig.suptitle("Component deletions minus SemRTA; paired group bootstrap 95% intervals")
    for ext in ("png", "pdf"): fig.savefig(output/f"component_ablation.{ext}", dpi=180)
    plt.close(fig)


def report(episodes_path, output, bootstrap):
    rows = read_jsonl(episodes_path)
    summary = analyze(episodes_path, output, bootstrap)
    for name in ("tradeoff.png", "tradeoff.pdf", "ablation.png", "ablation.pdf"):
        (output/name).unlink(missing_ok=True)
    with (output/"paired_deltas.csv").open() as handle:
        paired = list(csv.DictReader(handle))
    ref = [r for r in rows if r["method"] == "semrta"]
    groups = {r["group_id"] for r in ref}
    make_figures(summary, paired, output, len(ref), len(groups))
    strata = []
    for method in dict.fromkeys(r["method"] for r in rows):
        selected = [r for r in rows if r["method"] == method]
        for snr in sorted({r["snr_db"] for r in selected}):
            subset = [r for r in selected if r["snr_db"] == snr]
            strata.append({"method": method, "snr_db": snr, "n_records": len(subset),
                           **{metric: sum(r[metric] for r in subset)/len(subset) for metric in METRICS}})
    write_csv(output/"by_snr.csv", strata)
    original = (output/"RESULTS.md").read_text()
    lead = (f"# Frozen v2 fresh-group evaluation\n\n{len(ref):,} test recordings in {len(groups)} groups. "
            f"Seeds: {sorted({r['seed'] for r in ref})}. "
            "TTS speech, actual Whisper N-best decoding, unchanged Qwen v2 extraction, and planar simulation.\n\n"
            "`pooled_map_*` pools all five readings; `asr_top1_*` uses only the first. "
            "Every method, including a stronger pooled baseline and all component deletions, is retained.\n\n"
            "Intervals resample whole test groups and condition on the fitted training/calibration artifacts. "
            "They do not include uncertainty from refitting those artifacts. Consult per-seed results as well. "
            "A zero observed failure rate is not proof of zero risk.\n\n")
    (output/"RESULTS.md").write_text(lead+original.split("\n", 1)[1])
    return summary


def evaluate(root, study, config, signature, index):
    environment = runtime_check(study, "evaluation")
    seed, paths = seed_paths(study, config, index)
    output = paths["output"]
    output.mkdir(parents=True, exist_ok=True)
    with locked(output/".evaluation.lock"):
        speech_state = json.loads((output/"SPEECH_COMPLETE.json").read_text())
        if speech_state["signature"] != signature or any(digest(study/name) != h for name, h in speech_state["sha256"].items()):
            raise ValueError("speech stage is incomplete or its outputs changed")
        rows = read_jsonl(paths["parsed"])
        validate_predictions(rows, config, seed)
        sidecar = json.loads(paths["parsed"].with_suffix(".run.json").read_text())
        if not sidecar["completed"] or sidecar["output_sha256"] != digest(paths["parsed"]):
            raise ValueError("parser completion hash mismatch")
        checkpoint_signature = {"protocol": signature, "predictions_sha256": digest(paths["parsed"])}
        state_path = output/"EVALUATION_STATE.json"
        episodes_path = output/"episodes.jsonl"
        calibration_path = output/"calibration.json"
        if state_path.exists():
            previous = json.loads(state_path.read_text())
            if previous["signature"] != checkpoint_signature:
                raise ValueError("evaluation resume inputs differ")
            if digest(calibration_path) != previous["calibration_sha256"]:
                raise ValueError("saved calibration changed")
            if previous["completed"]:
                if digest(episodes_path) != previous["episodes_sha256"]:
                    raise ValueError("completed episode results changed")
                print(f"seed {seed}: completed evaluation hashes match; reusing results", flush=True)
                return
            calibration = json.loads(calibration_path.read_text())
        else:
            if episodes_path.exists() or calibration_path.exists():
                raise ValueError("untracked evaluation outputs exist; retain them and choose a new study path")
            calibration = fit(rows, config["alpha"])
            atomic_json(calibration_path, calibration)
            atomic_json(state_path, {"signature": checkpoint_signature, "completed": False,
                                    "calibration_sha256": digest(calibration_path)})
        test = [r for r in rows if r["split"] == "test"]
        methods = comparison_methods()
        existing = read_jsonl(episodes_path) if episodes_path.exists() else []
        done, expected = validate_episode_pairs(existing, test, methods)
        model = MissingModel.from_dict(calibration["model"])
        with episodes_path.open("a", encoding="utf-8") as handle:
            for index, row in enumerate(test):
                for name, method in methods.items():
                    if (row["id"], name) in done:
                        continue
                    result, _ = run_episode(input_for_method(row, name), method, model, calibration,
                                            dt=config["dt"], horizon=config["horizon_s"])
                    result.update(snr_db=row["audio"]["snr_db"], voice=row["audio"]["voice"])
                    handle.write(json.dumps(result, sort_keys=True, allow_nan=False)+"\n")
                handle.flush()
                if (index+1) % 100 == 0:
                    print(f"seed {seed}: evaluated recordings {index+1}/{len(test)}", flush=True)
        actual, _ = validate_episode_pairs(read_jsonl(episodes_path), test, methods)
        if actual != expected:
            raise ValueError("some method/record comparisons are missing")
        report(episodes_path, output, config["bootstrap"])
        atomic_json(state_path, {"signature": checkpoint_signature, "completed": True,
            "episodes_sha256": digest(episodes_path), "calibration_sha256": digest(calibration_path),
            "n_test_recordings": len(test), "n_episodes": len(actual), "environment": environment})
        print(f"seed {seed}: all {len(methods)} comparisons complete", flush=True)


def aggregate(root, study, config, signature):
    runtime_check(study, "aggregation")
    all_rows, inputs, used_groups = [], [], set()
    for index, seed in enumerate(config["seeds"]):
        _, paths = seed_paths(study, config, index)
        output = paths["output"]
        state = json.loads((output/"EVALUATION_STATE.json").read_text())
        if not state["completed"] or state["signature"]["protocol"] != signature:
            raise ValueError(f"seed {seed} evaluation not complete")
        path = output/"episodes.jsonl"
        if digest(path) != state["episodes_sha256"] or digest(output/"calibration.json") != state["calibration_sha256"]:
            raise ValueError("evaluation outputs changed")
        rows = read_jsonl(path)
        groups = {r["group_id"] for r in rows}
        if groups & used_groups or {r["seed"] for r in rows} != {seed}:
            raise ValueError("seed datasets overlap or contain unexpected seed labels")
        used_groups.update(groups)
        all_rows.extend(rows)
        inputs.append({"seed": seed, "path": str(path), "sha256": digest(path)})
    output = study/"aggregate"
    output.mkdir(parents=True, exist_ok=True)
    write_jsonl(output/"episodes.jsonl", all_rows)
    report(output/"episodes.jsonl", output, config["bootstrap"])
    atomic_json(output/"PROVENANCE.json", {"signature": signature, "inputs": inputs,
        "n_test_groups": len(used_groups), "n_episodes": len(all_rows),
        "pilot_seed900_excluded": True,
        "acoustic_predictions_source": "saved speech-stage outputs; see SPEECH_COMPLETE and audio/model hashes"})
    print(f"Combined report: {output/'RESULTS.md'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["preflight", "speech", "evaluate", "aggregate"])
    parser.add_argument("--root", default=".")
    parser.add_argument("--config", default="configs/frozen_v2_fresh.json")
    parser.add_argument("--index", type=int, default=0)
    args = parser.parse_args()
    root, study, config, signature = load_context(args.root, args.config)
    if args.stage == "preflight":
        print(f"Frozen: seeds={config['seeds']}; groups/seed={config['groups_per_seed']}; methods={len(comparison_methods())}")
        print(f"Study outputs: {study}")
    elif args.stage == "speech": speech(root, study, config, signature, args.index)
    elif args.stage == "evaluate": evaluate(root, study, config, signature, args.index)
    else: aggregate(root, study, config, signature)


if __name__ == "__main__":
    main()
