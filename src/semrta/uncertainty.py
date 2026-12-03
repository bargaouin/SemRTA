"""Train-only missing-candidate predictor; groupwise split conformal sets."""
from __future__ import annotations
from dataclasses import dataclass
import math
import numpy as np
from .contracts import Contract, parse

BOTTOM = "__none_of_the_above__"

@dataclass
class Candidates:
    contracts: list[Contract]
    masses: np.ndarray
    features: np.ndarray
    invalid_fraction: float


def compile_candidates(row):
    hyps = row["hypotheses"]
    if not hyps:
        return Candidates([], np.array([]), np.array([0., 0., 0., 0., 1., 1.]), 1.)
    scores = np.array([h["score"] for h in hyps], dtype=float)
    if not np.all(np.isfinite(scores)):
        raise ValueError("non-finite hypothesis score")
    masses = np.exp(scores - scores.max())
    masses /= masses.sum()
    unique, invalid = {}, 0.
    for h, mass in zip(hyps, masses):
        try:
            c = Contract.from_dict(h["contract"]) if "contract" in h else parse(h["text"])
        except (TypeError, ValueError, KeyError):
            invalid += float(mass)
            continue
        if c.key() not in unique:
            unique[c.key()] = [c, 0.]
        unique[c.key()][1] += float(mass)
    ordered = sorted(unique.values(), key=lambda x: -x[1])
    p = np.array([m for _, m in ordered])
    if len(p):
        p /= p.sum()
    entropy = float(-np.sum(masses*np.log(masses+1e-12)))
    ranked = np.sort(masses)[::-1]
    margin = float(ranked[0] - ranked[1]) if len(ranked) > 1 else float(ranked[0])
    features = np.array([float(ranked[0]), margin, entropy, len(ordered)/5., invalid,
                         float(row.get("no_speech_prob", 0.))])
    return Candidates([c for c, _ in ordered], p, features, invalid)


def true_label(row, candidates):
    key = Contract.from_dict(row["truth"]).key()
    return key if any(c.key() == key for c in candidates.contracts) else BOTTOM


@dataclass
class MissingModel:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    @classmethod
    def fit(cls, rows):
        if not rows or any(r["split"] != "train" for r in rows):
            raise ValueError("missing-candidate model requires only training rows")
        cs = [compile_candidates(r) for r in rows]
        x = np.array([c.features for c in cs])
        y = np.array([true_label(r, c) == BOTTOM for r, c in zip(rows, cs)], dtype=float)
        mean, scale = x.mean(0), np.maximum(x.std(0), 0.05)
        z = np.column_stack([np.ones(len(x)), (x-mean)/scale])
        w = np.zeros(z.shape[1])
        w[0] = np.log((y.sum()+1)/(len(y)-y.sum()+1))
        for _ in range(800):
            p = 1/(1+np.exp(-np.clip(z@w, -30, 30)))
            grad = z.T@(p-y)/len(y) + 0.01*np.r_[0., w[1:]]
            w -= .15*grad
        return cls(mean, scale, w)

    def probability(self, c):
        if not c.contracts:
            return 1.
        z = np.r_[1., (c.features-self.mean)/self.scale]
        return float(np.clip(1/(1+np.exp(-np.clip(z@self.weights, -30, 30))), .001, .999))

    def to_dict(self):
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist(), "weights": self.weights.tolist()}

    @classmethod
    def from_dict(cls, d):
        return cls(*(np.array(d[k], dtype=float) for k in ("mean", "scale", "weights")))


def probabilities(candidates, model):
    bottom = model.probability(candidates)
    p = {c.key(): float((1-bottom)*mass) for c, mass in zip(candidates.contracts, candidates.masses)}
    p[BOTTOM] = bottom
    return p


def finite_quantile(scores, alpha):
    if not 0 < alpha < 1 or not scores:
        raise ValueError("invalid calibration size or alpha")
    k = math.ceil((len(scores)+1)*(1-alpha))
    # Infinity is required when the finite-sample rank exceeds sample size.
    return float(sorted(scores)[k-1]) if k <= len(scores) else float("inf")


def calibrate(rows, model, alpha=.1):
    if not rows or any(r["split"] != "calibration" for r in rows):
        raise ValueError("calibration requires only calibration rows")
    grouped = {}
    for row in rows:
        c = compile_candidates(row)
        score = 1-probabilities(c, model)[true_label(row, c)]
        grouped[row["group_id"]] = max(grouped.get(row["group_id"], 0.), score)
    q = finite_quantile(list(grouped.values()), alpha)
    return {"alpha": alpha, "q": None if math.isinf(q) else q, "n_groups": len(grouped),
            "unit": "max score over all records in a minimal-pair group", "model": model.to_dict()}


def select(candidates, model, calibration, q_override=None, include_unknown=True):
    q = calibration["q"] if q_override is None else q_override
    q = float("inf") if q is None else q
    p = probabilities(candidates, model) if include_unknown else {
        c.key(): float(mass) for c, mass in zip(candidates.contracts, candidates.masses)}
    keys = {key for key, value in p.items() if 1-value <= q+1e-12}
    return [c for c in candidates.contracts if c.key() in keys], BOTTOM in keys, keys
