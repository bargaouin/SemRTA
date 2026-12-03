"""Controlled transcript-error benchmark. These are NOT observed ASR outputs."""
from __future__ import annotations
from dataclasses import replace
from pathlib import Path
import numpy as np
from .contracts import Contract, render
from .io import write_jsonl, save_json, digest

FAMILIES = ("negation", "entity", "speed", "clearance", "temporal", "missing", "unreachable", "benign")

def make_world(rng, unreachable=False, stress=False):
    shift = float(rng.uniform(-0.35, 0.35))
    cy = 3.0 + shift
    world = {
        "bounds": [0.0, 10.0, 0.0, 6.0], "start": [1.0, cy],
        "stations": {"D": [9.0, cy], "B": [9.0, 5.1], "E": [9.0, 1.0],
                     "G": [8.5, 5.5], "P": [2.0, 5.2], "T": [2.0, 0.8]},
        "zones": {"bay4": [4.0, 6.0, cy-0.65, cy+0.65], "bay2": [6.3, 7.7, cy-0.5, cy+1.2]},
        "person_origin": [float(rng.uniform(6.7, 7.3)), cy],
        "person_speed": float(rng.uniform(0.10, 0.18)), "person_stop_y": 5.5,
        "observation_radius": 0.12 if not stress else 0.30,
        "actuation_bound": 0.01, "near_radius": 1.65,
    }
    if unreachable:
        world["stations"]["D"] = [5.0, cy]
    return world


def _pair(family):
    base = Contract("D")
    if family in ("negation", "missing", "unreachable"):
        return [replace(base, forbidden=("bay4",)), base]
    if family == "entity":
        return [base, replace(base, goal="B")]
    if family == "speed":
        return [replace(base, near_speed=0.25), base]
    if family == "clearance":
        return [replace(base, clearance=1.1), base]
    if family == "temporal":
        return [replace(base, after_person=True), base]
    return [replace(base, goal="E"), replace(base, goal="G")]


def generate(path, n_groups=240, seed=0, stress=False):
    if n_groups < 24:
        raise ValueError("use at least 24 independent groups")
    rng = np.random.default_rng(seed)
    assignments = np.array(["train"] * int(n_groups*.4) + ["calibration"] * int(n_groups*.2))
    assignments = np.concatenate([assignments, np.array(["test"] * (n_groups-len(assignments)))])
    rng.shuffle(assignments)  # whole minimal pairs share a split
    rows = []
    for g in range(n_groups):
        # IID draws from a balanced mixture; do not cycle deterministic families by split.
        family = str(rng.choice(FAMILIES))
        pair = _pair(family)
        world = make_world(rng, family == "unreachable", stress)
        for side, true in enumerate(pair):
            alternate = pair[1-side]
            if family == "benign":
                alternate = replace(true, forbidden=("bay4",))
            mode = str(rng.choice(["correct", "ambiguous", "wrong", "missing"], p=[.48, .25, .22, .05]))
            if family == "missing":
                mode = "missing"
            if stress:
                mode = str(rng.choice(["ambiguous", "wrong", "missing"], p=[.2, .35, .45]))
            weights = {"correct": [.87, .10, .03], "ambiguous": [.49, .46, .05],
                       "wrong": [.61, .35, .04], "missing": [.39, .34, .27]}[mode]
            if mode == "correct" or mode == "ambiguous":
                candidates = [true, alternate]
            elif mode == "wrong":
                candidates = [alternate, true]
            else:
                # Shared semantic failure: every valid reading may lose the same
                # constraint while agreeing on the goal. Goal disagreement alone
                # must not make missing-intent detection redundant by construction.
                third = replace(alternate, speed=.6 if alternate.speed != .6 else .8)
                candidates = [alternate, third]
            texts = [render(c, int(rng.integers(0, 4))) for c in candidates] + ["please handle this uncertain instruction"]
            masses = np.array(weights) * rng.uniform(.88, 1.12, 3)
            masses /= masses.sum()
            no_speech = float(rng.uniform(.35, .75) if mode == "missing" else rng.uniform(0, .12))
            # This deliberately correlated synthetic feature is disclosed in DATASET_CARD.
            if stress:
                no_speech = float(rng.uniform(0, .15))
            group = f"seed{seed:03d}-g{g:05d}" + ("-stress" if stress else "")
            rows.append({
                "schema_version": 1, "id": f"{group}-v{side}", "group_id": group,
                "seed": seed, "split": str(assignments[g]) if not stress else "test",
                "family": family, "variant": side, "world": world,
                "command": render(true, int(rng.integers(0, 4))), "truth": true.to_dict(),
                "hypotheses": [{"text": t, "score": float(np.log(m))} for t, m in zip(texts, masses)],
                "no_speech_prob": no_speech, "evidence_level": "controlled_transcript",
                "generation_metadata": {"mode": mode, "distribution": "stress" if stress else "iid"},
            })
    write_jsonl(path, rows)
    save_json(Path(path).with_suffix(".manifest.json"), {
        "schema_version": 1, "seed": seed, "n_groups": n_groups, "n_records": len(rows),
        "sha256": digest(path), "source": "programmatic controlled transcript perturbations",
        "split_unit": "minimal-pair group", "is_real_asr": False,
        "warning": "Balanced stress benchmark; error frequencies are designed, not estimated from speech.",
    })
    return rows
