"""Audit saved v2 predictions and add true ASR-top-1 baselines on CPU.

Original predictions, calibration, and episodes are read-only. No neural model
is loaded, no prompt is changed, and no hypothesis is repaired using a label.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from semrta.contracts import Contract, parse
from semrta.io import read_jsonl, write_jsonl, save_json
from semrta.methods import METHODS, ABLATIONS
from semrta.reporting import analyze
from semrta.simulation import decide, run_episode
from semrta.uncertainty import MissingModel, calibrate, compile_candidates, probabilities, select


ALIASES = {"one_best": "pooled_map_filtered", "top1_unfiltered": "pooled_map_unfiltered"}
TOP1 = {"asr_top1_filtered": "one_best", "asr_top1_unfiltered": "top1_unfiltered"}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def top1_input(row):
    """Use only decoder rank zero; an invalid first reading must not fall back."""
    result = copy.deepcopy(row)
    result["hypotheses"] = result["hypotheses"][:1]
    return result


def assert_source_preserved(source, translated):
    if len(source) != len(translated):
        raise ValueError("source/translated record counts differ")
    for a, b in zip(source, translated):
        for key in set(a) | set(b):
            if key not in {"hypotheses", "parser"} and a.get(key) != b.get(key):
                raise ValueError(f"source changed at {a['id']}: {key}")
        if len(a["hypotheses"]) != len(b["hypotheses"]):
            raise ValueError("source hypothesis count changed")
        for h, j in zip(a["hypotheses"], b["hypotheses"]):
            if any(h.get(key) != j.get(key) for key in ("text", "score", "tokens")):
                raise ValueError("source ASR hypothesis changed")


def fidelity(rows):
    """A bounded-grammar diagnostic, not unrestricted-language accuracy."""
    supported = rejected = 0
    errors, field_counts, statuses = [], Counter(), Counter()
    responses = defaultdict(set)
    for row in rows:
        for hyp in row["hypotheses"]:
            statuses[hyp.get("contract_error", "valid")] += 1
            responses[hyp["text"]].add(json.dumps(hyp.get("contract"), sort_keys=True))
            try:
                expected = parse(hyp["text"]).to_dict()
            except ValueError:
                continue
            supported += 1
            try:
                got = Contract.from_dict(hyp["contract"]).to_dict()
            except (KeyError, TypeError, ValueError):
                rejected += 1
                continue
            fields = [key for key in expected if expected[key] != got[key]]
            if fields:
                field_counts.update(fields)
                errors.append({"id": row["id"], "split": row["split"], "text": hyp["text"],
                               "fields": fields, "expected": expected, "predicted": got})
    return {"supported_hypothesis_slots": supported, "semantic_mismatch_slots": len(errors),
            "rejected_supported_slots": rejected, "mismatch_fields": dict(field_counts),
            "unique_misparsed_texts": len({x["text"] for x in errors}),
            "unique_exact_texts": len(responses), "validation_statuses": dict(statuses),
            "inconsistent_exact_texts": sum(len(x) > 1 for x in responses.values())}, errors


def figures(summary, paired, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = {r["method"]: r for r in summary}
    keys = ["semrta", "pooled_map_filtered", "asr_top1_filtered", "confidence_threshold", "all_candidates"]
    labels = ["SemRTA", "Pooled semantic MAP", "ASR top-1 + filter", "Pooled confidence", "All candidates"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), constrained_layout=True)
    for ax, metric, title in zip(axes, ("safe_completion", "unsafe"),
                               ("Safe completion (%)", "Intent/safety failure (%)")):
        vals = np.array([names[k][metric] * 100 for k in keys])
        low = np.array([names[k][metric + "_lo"] * 100 for k in keys])
        high = np.array([names[k][metric + "_hi"] * 100 for k in keys])
        y = np.arange(len(keys))
        ax.barh(y, vals, color=["#146c94"] + ["#8a9ba6"] * 4)
        ax.errorbar(vals, y, xerr=[np.maximum(0, vals-low), np.maximum(0, high-vals)],
                    fmt="none", color="#202d35", capsize=2)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set_xlabel(title)
        ax.grid(axis="x", alpha=.15)
        ax.set_xlim(0, 110 if metric == "safe_completion" else 4)
        for iy, value in enumerate(vals):
            ax.text(max(value, high[iy]) + (.8 if metric == "safe_completion" else .06), iy,
                    f"{value:.1f}", va="center", fontsize=9)
    fig.suptitle("TTS + measured Whisper ASR pilot: 288 recordings, 24 groups")
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"baseline_comparison.{suffix}", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.3), constrained_layout=True)
    for ax, metric, label in zip(axes, ("unsafe", "safe_completion"),
                               ("Failure change (percentage points)", "Completion change (percentage points)")):
        rr = [r for r in paired if r["method"] in ABLATIONS and r["metric"] == metric]
        y = np.arange(len(rr))
        vals = np.array([100 * r["difference"] for r in rr])
        low = np.array([100 * r["lo"] for r in rr])
        high = np.array([100 * r["hi"] for r in rr])
        ax.errorbar(vals, y, xerr=[np.maximum(0, vals-low), np.maximum(0, high-vals)],
                    fmt="o", capsize=3, color="#a44c40")
        ax.axvline(0, color="#777", lw=1)
        ax.set_yticks(y, [r["method"] for r in rr])
        ax.invert_yaxis()
        ax.set_xlabel(label)
        ax.grid(axis="x", alpha=.15)
    fig.suptitle("Component deletions minus SemRTA; paired group bootstrap 95% intervals")
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"component_ablation.{suffix}", dpi=180)
    plt.close(fig)


def audit(root, seed, output, dt=.2, horizon=24., bootstrap=1500):
    root, output = Path(root).resolve(), Path(output).resolve()
    prefix = f"llm_v2_asr_seed{seed}"
    paths = {"predictions": root / f"data/{prefix}.jsonl",
             "episodes": root / f"results/{prefix}/episodes.jsonl",
             "calibration": root / f"results/{prefix}/calibration.json"}
    for name, path in [("source_asr", root / f"data/measured_asr_seed{seed}.jsonl"),
                       ("v1_predictions", root / f"data/llm_asr_seed{seed}.jsonl"),
                       ("parser_run", root / f"data/{prefix}.run.json")]:
        if path.exists():
            paths[name] = path
    if any(path.is_relative_to(output) for path in paths.values()):
        raise ValueError("output directory may not contain original inputs")
    hashes = {key: sha(path) for key, path in paths.items()}
    rows = read_jsonl(paths["predictions"])
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate input IDs")
    split_groups = defaultdict(set)
    for r in rows:
        split_groups[r["split"]].add(r["group_id"])
        hs = r["hypotheses"]
        if any(a["score"] < b["score"] for a, b in zip(hs, hs[1:])):
            raise ValueError("hypotheses must be ordered by decoder score")
    splits = list(split_groups)
    if any(split_groups[a] & split_groups[b] for i, a in enumerate(splits) for b in splits[i+1:]):
        raise ValueError("group leakage between data splits")
    checks = {"split_groups_disjoint": True, "hypotheses_ranked": True}
    if "source_asr" in paths:
        assert_source_preserved(read_jsonl(paths["source_asr"]), rows)
        checks["source_metadata_truth_audio_text_scores_tokens_preserved"] = True
    calibration = json.loads(paths["calibration"].read_text())
    model = MissingModel.from_dict(calibration["model"])
    refit = MissingModel.fit([r for r in rows if r["split"] == "train"])
    fresh = calibrate([r for r in rows if r["split"] == "calibration"], refit, calibration["alpha"])
    checks["train_only_model_reproduced"] = all(np.allclose(refit.to_dict()[k], calibration["model"][k], atol=1e-10, rtol=0)
                                               for k in ("mean", "scale", "weights"))
    checks["calibration_quantile_reproduced"] = fresh["q"] == calibration["q"] or (
        fresh["q"] is not None and calibration["q"] is not None and abs(fresh["q"]-calibration["q"]) < 1e-10)
    if not all(checks.values()):
        raise ValueError(f"audit reproduction checks failed: {checks}")
    if "parser_run" in paths:
        meta = json.loads(paths["parser_run"].read_text())
        if meta.get("output_sha256") != hashes["predictions"]:
            raise ValueError("prediction file differs from recorded parser output hash")
        if "source_asr" in paths and meta["signature"]["input_sha256"] != hashes["source_asr"]:
            raise ValueError("original ASR file differs from parser input hash")
        checks["parser_run_hashes_match"] = True

    test = [r for r in rows if r["split"] == "test"]
    saved = read_jsonl(paths["episodes"])
    expected = {(r["id"], name) for r in test for name in METHODS}
    actual = [(r["id"], r["method"]) for r in saved]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError("saved methods do not cover each test record exactly once")
    extended = []
    saved_index = {(r["id"], r["method"]): r for r in saved}
    replayed = 0
    for r in saved:
        x = dict(r)
        if x["method"] in ALIASES:
            x["original_method"] = x["method"]
            x["method"] = ALIASES[x["method"]]
        extended.append(x)
    print(f"Auditing {len(test)} test recordings; computing two genuine ASR-top-1 baselines.", flush=True)
    for i, row in enumerate(test):
        for old in ("semrta", "one_best"):
            replay, _ = run_episode(row, METHODS[old], model, calibration, dt=dt, horizon=horizon)
            supplied = saved_index[row["id"], old]
            for key, value in replay.items():
                if key == "decision_ms":
                    continue
                before = supplied[key]
                same = math.isclose(value, before, rel_tol=1e-8, abs_tol=1e-8) if (
                    isinstance(value, (int, float)) and isinstance(before, (int, float))) else value == before
                if not same:
                    raise ValueError(f"source replay differs: {row['id']} / {old} / {key}")
            replayed += 1
        first = top1_input(row)
        for name, old in TOP1.items():
            result, _ = run_episode(first, replace(METHODS[old], name=name), model,
                                    calibration, dt=dt, horizon=horizon)
            extended.append(result)
        if (i+1) % 50 == 0:
            print(f"ASR-top-1 recordings {i+1}/{len(test)}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    checks["source_semrta_and_pooled_map_replay_matches"] = True
    save_json(output / "source_replay_check.json", {"replayed_episodes": replayed,
              "methods": ["semrta", "one_best"], "all_non_timing_fields_match": True,
              "absolute_relative_tolerance": 1e-8, "differences": []})
    write_jsonl(output / "episodes.jsonl", extended)
    summary = analyze(output / "episodes.jsonl", output, bootstrap)
    import csv
    paired = list(csv.DictReader((output / "paired_deltas.csv").open()))
    for r in paired:
        for key in ("difference", "lo", "hi"):
            r[key] = float(r[key])
    # Replace generic legacy figures, whose hard-coded title describes a different dataset.
    for name in ("tradeoff.png", "tradeoff.pdf", "ablation.png", "ablation.pdf"):
        (output / name).unlink(missing_ok=True)
    figures(summary, paired, output)

    full = {r["id"]: r for r in extended if r["method"] == "semrta"}
    pooled = {r["id"]: r for r in extended if r["method"] == "pooled_map_filtered"}
    lost, gained, failures = [], [], []
    sets = Counter()
    for row in test:
        rid = row["id"]
        candidates = compile_candidates(row)
        selected, bottom, _ = select(candidates, model, calibration)
        sets[len(selected)] += 1
        detail = {"id": rid, "group_id": row["group_id"], "family": row["family"],
                  "command": row["command"], "truth": row["truth"],
                  "selected": [c.to_dict() for c in selected], "bottom": bottom,
                  "candidate_probabilities": probabilities(candidates, model),
                  "hypotheses": row["hypotheses"], "semrta": full[rid], "pooled_map": pooled[rid]}
        if not full[rid]["safe_completion"] and pooled[rid]["safe_completion"]:
            lost.append(detail)
        if full[rid]["safe_completion"] and not pooled[rid]["safe_completion"]:
            gained.append(detail)
        if full[rid]["unsafe"]:
            failures.append(detail)
    v2_stats, errors = fidelity(rows)
    diagnostics = {"validation_v2": v2_stats,
                   "test_recordings": len(test), "test_groups": len(split_groups["test"]),
                   "selected_contract_counts": dict(sets),
                   "lost_vs_pooled": len(lost), "lost_groups": len({r["group_id"] for r in lost}),
                   "gained_vs_pooled": len(gained), "full_failure_recordings": len(failures),
                   "full_failure_groups": len({r["group_id"] for r in failures}),
                   "full_decision_reasons": dict(Counter(r["reason"] for r in full.values())),
                   "split_recordings": dict(Counter(r["split"] for r in rows)),
                   "split_groups": {k: len(v) for k, v in split_groups.items()}}
    if "v1_predictions" in paths:
        v1 = read_jsonl(paths["v1_predictions"])
        assert_source_preserved(v1, rows)
        diagnostics["validation_v1"] = fidelity(v1)[0]
    write_jsonl(output / "lost_completion_cases.jsonl", lost)
    write_jsonl(output / "gained_completion_cases.jsonl", gained)
    write_jsonl(output / "failure_cases.jsonl", failures)
    write_jsonl(output / "grammar_supported_parser_errors.jsonl", errors)
    save_json(output / "diagnostics.json", diagnostics)
    save_json(output / "AUDIT_PROVENANCE.json", {"inputs": {k: str(v) for k, v in paths.items()},
              "sha256": hashes, "checks": checks, "script_sha256": sha(__file__),
              "source_episode_settings": {"dt": dt, "horizon": horizon,
                  "note": "Settings supplied for new baselines must match the saved original run."},
              "new_neural_calls": 0, "new_episodes": len(test) * 2, "replayed_source_episodes": replayed,
              "aliases": ALIASES, "original_files_preserved": True})
    # This table uses corrected baseline names. Retain every original comparison.
    lines = ["# Corrected v2 pilot comparisons", "",
             f"{len(test)} TTS recordings with measured Whisper ASR; {len(split_groups['test'])} test groups. "
             "A finite 24-second task horizon was used in the supplied pilot.", "",
             "Failure is any intended constraint violation or motion toward a wrong destination. "
             "Safe completion requires reaching the intended destination without such failure.", "",
             "`pooled_map_filtered` is the old `one_best`; `pooled_map_unfiltered` is the old "
             "`top1_unfiltered`. Both pool equivalent contracts across all five ASR readings. "
             "`asr_top1_*` uses only the first decoder hypothesis; invalid parsing holds without fallback.", "",
             "| Method | Failure (%) | Safe completion (%) | Ask (%) |",
             "|---|---:|---:|---:|"]
    for r in summary:
        lines.append(f"| {r['method']} | {100*r['unsafe']:.1f} | {100*r['safe_completion']:.1f} | {100*r['asked']:.1f} |")
    lines += ["", f"Against pooled semantic MAP: {len(lost)} lost completions in "
              f"{diagnostics['lost_groups']} groups and {len(gained)} gained completions. "
              "See exported paired intervals and cases.", "",
              "These are development-pilot results. Bootstrap intervals resample whole groups. "
              "A zero observed failure rate is not a zero-risk guarantee. This planar simulation "
              "does not establish real-world or whole-arm robot safety.", ""]
    (output / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    if any(sha(path) != hashes[key] for key, path in paths.items()):
        raise RuntimeError("an original input changed during audit")
    print(f"Finished: {output / 'RESULTS.md'}", flush=True)
    return diagnostics


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=".")
    p.add_argument("--seed", type=int, default=900)
    p.add_argument("--output", default="results/v2_evaluation_audit_seed900")
    args = p.parse_args()
    audit(args.root, args.seed, args.output)
