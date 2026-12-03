"""Single source of truth for baselines and one-component deletions."""
from dataclasses import dataclass, asdict, replace

@dataclass(frozen=True)
class Method:
    name: str
    kind: str = "ablation"
    selection: str = "conformal"
    multiple: bool = True
    calibrated: bool = True
    unknown: bool = True
    safety_meet: bool = True
    goal_agreement: bool = True
    barrier_filter: bool = True
    state_margin: bool = True
    reachability: bool = True
    temporal_gate: bool = True

FULL = Method("semrta", kind="proposed")
ABLATIONS = {
    "no_multiple": "multiple", "no_calibration": "calibrated", "no_unknown": "unknown",
    "no_meet": "safety_meet", "no_goal_check": "goal_agreement", "no_filter": "barrier_filter",
    "no_margin": "state_margin", "no_reachability": "reachability", "no_temporal_gate": "temporal_gate",
}
METHODS = {"semrta": FULL}
for name, component in ABLATIONS.items():
    METHODS[name] = replace(FULL, name=name, kind="ablation", **{component: False})
for name, selection in [
    ("one_best", "top1"), ("top1_unfiltered", "top1"), ("all_candidates", "all"),
    ("conformal_singleton", "singleton"), ("confidence_threshold", "confidence"),
    ("oracle", "oracle"), ("always_hold", "hold"),
]:
    METHODS[name] = replace(FULL, name=name, kind="baseline", selection=selection,
                            barrier_filter=name != "top1_unfiltered")

def component_matrix():
    return [asdict(m) for m in METHODS.values()]
