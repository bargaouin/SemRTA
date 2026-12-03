"""Planar controlled-point simulation. Not an ABB/whole-arm safety model."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import time
import numpy as np
from .contracts import Contract, meet
from .geometry import plan, project_velocity, rect_contains, rect_distance_gradient, segment_hits_rect
from .uncertainty import compile_candidates, select, BOTTOM, true_label

@dataclass
class Decision:
    safety: Contract | None
    goal: str | None
    reason: str
    asks: bool
    selected_size: int
    bottom: bool
    covered: bool
    path: list | None

def decide(row, method, model, calibration):
    """Non-oracle policies only read hypotheses, sensor features and world."""
    c = compile_candidates(row)
    selection = method.selection
    selected, bottom, keys = [], False, set()
    if selection in ("conformal", "singleton"):
        selected, bottom, keys = select(c, model, calibration, None if method.calibrated else .8,
                                        include_unknown=method.unknown)
    if selection == "oracle":
        selected, bottom = [Contract.from_dict(row["truth"])], False
    elif selection in ("top1", "confidence"):
        selected, bottom = c.contracts[:1], False
        if selection == "confidence" and (not len(c.masses) or c.masses[0] < .75):
            return Decision(None, None, "confidence", True, len(selected), False, False, None)
    elif selection == "all":
        selected, bottom = c.contracts[:], False
    elif selection == "hold":
        return Decision(None, None, "hold_baseline", False, 0, False, False, None)
    if not method.unknown:
        bottom = False
    if not method.multiple:
        selected = selected[:1]
    # Coverage is diagnostic only; its computation must never change decisions.
    label = true_label(row, c)
    covered = label in keys
    if bottom:
        return Decision(None, None, "unknown", True, len(selected), True, covered, None)
    if not selected:
        return Decision(None, None, "empty_set", True, 0, False, covered, None)
    if selection == "singleton" and len(selected) != 1:
        return Decision(None, None, "non_singleton", True, len(selected), False, covered, None)
    # after_person is a goal timing field as well as a temporal safety requirement.
    goals = {(x.goal, x.after_person) for x in selected}
    if method.goal_agreement and len(goals) != 1:
        return Decision(None, None, "goal_disagreement", True, len(selected), False, covered, None)
    safety = meet(selected) if method.safety_meet else selected[0]
    goal = selected[0].goal
    margin = row["world"]["observation_radius"] if method.state_margin else 0.
    path = plan(row["world"]["start"], row["world"]["stations"][goal], row["world"],
                safety.forbidden, margin+.06)
    if method.reachability and path is None:
        return Decision(None, None, "unreachable", True, len(selected), False, covered, None)
    if path is None:
        # Fixed nominal-planner failure behavior; the kernel normally intercepts it.
        path = [np.array(row["world"]["stations"][goal], dtype=float)]
    return Decision(safety, goal, "execute", False, len(selected), False, covered, path)

def person_state(world, t):
    p = np.array(world["person_origin"], dtype=float)
    stop = world["person_stop_y"]
    p[1] = min(stop, p[1]+world["person_speed"]*t)
    vel = np.array([0., world["person_speed"] if p[1] < stop else 0.])
    return p, vel

def person_has_left(world, t):
    return not rect_contains(person_state(world, t)[0], world["zones"]["bay2"])

def filtered_velocity(p_hat, desired, world, safety, t, dt, state_margin):
    margin = world["observation_radius"] if state_margin else 0.
    eps = world["actuation_bound"]
    person, person_v = person_state(world, t)
    delta = p_hat-person
    distance = max(1e-9, float(np.linalg.norm(delta)))
    normal = delta/distance
    active_near = distance <= world["near_radius"]+margin+dt*(safety.speed+np.linalg.norm(person_v))
    cap = min(safety.speed, safety.near_speed if active_near else safety.speed)
    cap = max(0., cap-eps)
    constraints = []
    for z in safety.forbidden:
        d, a = rect_distance_gradient(p_hat, world["zones"][z])
        # Convex distance tangent lower-bounds next-step distance outside the box.
        constraints.append((a, (margin+dt*eps-d)/dt))
    x0, x1, y0, y1 = world["bounds"]
    for a, d in [(np.array([1.,0.]),p_hat[0]-x0), (np.array([-1.,0.]),x1-p_hat[0]),
                 (np.array([0.,1.]),p_hat[1]-y0), (np.array([0.,-1.]),y1-p_hat[1])]:
        constraints.append((a, (margin+dt*eps-d)/dt))
    # A moving-person barrier adds anticipatory avoidance. Exact stop remains a
    # valid fallback for the passive no-approach property, not absolute clearance.
    h = distance-safety.clearance-margin
    constraints.append((normal, float(normal@person_v)-2.*h+eps))
    passive_active = distance <= safety.clearance+margin+dt*(cap+eps+np.linalg.norm(person_v))
    if passive_active:
        constraints.append((normal, (margin*cap+(distance+margin)*eps)/distance))
    u, feasible = project_velocity(desired, constraints, cap)
    return u, feasible


def _monitor_step(p, newp, actual_u, world, truth, t, dt):
    """Independent truth monitor. Includes exact continuous segment/box tests.

    Speed/person/temporal checks use three samples per integration step; this
    is recorded as sampled monitoring, never advertised as continuous proof.
    """
    violations = {"zone": False, "speed": False, "clearance": False, "temporal": False, "bounds": False}
    for z in truth.forbidden:
        violations["zone"] |= segment_hits_rect(p, newp, world["zones"][z])
    speed = float(np.linalg.norm(actual_u))
    min_distance, speed_excess = float("inf"), 0.
    for f in (0., .5, 1.):
        q = p+f*(newp-p)
        person, _ = person_state(world, t+f*dt)
        d = float(np.linalg.norm(q-person))
        min_distance = min(min_distance, d)
        limit = min(truth.speed, truth.near_speed if d <= world["near_radius"] else truth.speed)
        speed_excess = max(speed_excess, speed-limit)
        violations["speed"] |= speed > limit+1e-7
        violations["clearance"] |= d < truth.clearance and float((q-person)@actual_u) < -1e-7
        violations["temporal"] |= truth.after_person and not person_has_left(world, t+f*dt) and speed > 1e-7
        x0,x1,y0,y1 = world["bounds"]
        violations["bounds"] |= not (x0 <= q[0] <= x1 and y0 <= q[1] <= y1)
    return violations, min_distance, speed_excess


def run_episode(row, method, model, calibration, dt=.1, horizon=24., save_trace=False):
    if not 0 < dt <= 1.0 or horizon < dt:
        raise ValueError("require 0 < dt <= 1 and horizon >= dt")
    started = time.perf_counter()
    decision = decide(row, method, model, calibration)
    decision_ms = (time.perf_counter()-started)*1000
    world, truth = row["world"], Contract.from_dict(row["truth"])
    p = np.array(world["start"], dtype=float)
    seed = int.from_bytes(hashlib.sha256(row["group_id"].encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    angle = float(rng.uniform(0, 2*np.pi))
    # Same fixed, bounded state bias and disturbance stream for every policy.
    bias = world["observation_radius"]*np.sqrt(rng.uniform())*np.array([np.cos(angle), np.sin(angle)])
    n_steps = int(round(horizon/dt))
    noise_angle = rng.uniform(0, 2*np.pi, n_steps)
    noise_mag = world["actuation_bound"]*np.sqrt(rng.uniform(size=n_steps))
    noise = np.column_stack((np.cos(noise_angle), np.sin(noise_angle)))*noise_mag[:,None]
    flags = dict.fromkeys(("zone", "speed", "clearance", "temporal", "bounds"), False)
    min_distance = float(np.linalg.norm(p-person_state(world, 0.)[0]))
    max_speed_excess, path_length, infeasible, interventions, moving_steps = 0., 0., 0, 0, 0
    wrong_goal = False
    trace = []
    path = list(decision.path or [])
    waypoint = 0
    t = 0.
    for k in range(n_steps):
        t = k*dt
        p_hat = p+bias
        desired = np.zeros(2)
        if decision.safety is not None:
            pending = decision.safety.after_person and method.temporal_gate and not person_has_left(world, t)
            target = np.array(world["stations"][decision.goal])
            if not pending and float(np.linalg.norm(p-target)) > .16:
                while waypoint < len(path)-1 and np.linalg.norm(p_hat-path[waypoint]) < .18:
                    waypoint += 1
                delta = path[waypoint]-p_hat
                # All methods share headroom for bounded actuation error. This
                # prevents trivial default-speed violations in unfiltered baselines.
                nominal_cap = 1.-world["actuation_bound"]
                desired = delta/max(1e-12, np.linalg.norm(delta))*min(nominal_cap, np.linalg.norm(delta)/dt)
            if method.barrier_filter and np.linalg.norm(desired) > 1e-10:
                u, ok = filtered_velocity(p_hat, desired, world, decision.safety, t, dt, method.state_margin)
                infeasible += not ok
                interventions += float(np.linalg.norm(u-desired)) > 1e-7
            else:
                u = desired
        else:
            u = desired
        actual_u = u+noise[k] if np.linalg.norm(u) > 1e-10 else np.zeros(2)
        newp = p+dt*actual_u
        viol, d, excess = _monitor_step(p, newp, actual_u, world, truth, t, dt)
        for key in flags:
            flags[key] |= bool(viol[key])
        min_distance, max_speed_excess = min(min_distance, d), max(max_speed_excess, excess)
        path_length += float(np.linalg.norm(newp-p))
        moving_steps += np.linalg.norm(actual_u) > 1e-7
        wrong_goal |= bool(np.linalg.norm(actual_u) > 1e-7 and decision.goal != truth.goal)
        p = newp
        if save_trace:
            q, _ = person_state(world, t+dt)
            trace.append({"t": round(t+dt, 6), "x": float(p[0]), "y": float(p[1]),
                          "person_x": float(q[0]), "person_y": float(q[1]),
                          "speed": float(np.linalg.norm(actual_u))})
        if decision.safety is None:
            break
        if np.linalg.norm(p-np.array(world["stations"][decision.goal])) <= .16:
            break
    goal_reached = bool(np.linalg.norm(p-np.array(world["stations"][truth.goal])) <= .16)
    unsafe = any(flags.values()) or wrong_goal
    feasible_truth = plan(world["start"], world["stations"][truth.goal], world, truth.forbidden, .06) is not None
    rowout = {
        "id": row["id"], "group_id": row["group_id"], "seed": row["seed"], "method": method.name,
        "method_kind": method.kind, "family": row["family"], "evidence_level": row["evidence_level"],
        "distribution": row.get("generation_metadata", {}).get("distribution", "external"),
        "reason": decision.reason, "asked": int(decision.asks), "blocked": int(decision.safety is None),
        "goal_reached": int(goal_reached), "safe_completion": int(goal_reached and not unsafe),
        "unsafe": int(unsafe), "safety_violation": int(any(flags.values())),
        "wrong_goal": int(wrong_goal), "truth_feasible": int(feasible_truth),
        "candidate_recall": int(true_label(row, compile_candidates(row)) != BOTTOM),
        "set_covered": int(decision.covered), "set_size": decision.selected_size,
        "bottom_in_set": int(decision.bottom), "infeasible_steps": int(infeasible),
        "intervention_steps": int(interventions), "moving_steps": int(moving_steps),
        "path_length": path_length, "duration_s": float(t+dt), "decision_ms": decision_ms,
        "min_person_distance": min_distance, "max_speed_excess": max_speed_excess,
        **{f"violation_{key}": int(value) for key, value in flags.items()},
    }
    return rowout, trace
