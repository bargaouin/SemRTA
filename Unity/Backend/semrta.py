"""SemRTA virtual experiment. No EGM, UDP, RWS, or hardware command path.

The controlled plant is a planar point with a kinematic GoFa visualization.
Synthetic calibration is a development fixture, not coverage for microphone audio.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import hashlib
import itertools
import json
import math
import re
import heapq
import os
from pathlib import Path
import numpy as np

VERSION = "semrta-virtual-1.0"
BOT = "__none_of_the_above__"


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2), encoding="utf-8")
    tmp.replace(path)


@dataclass(frozen=True)
class Contract:
    goal: str
    after: str = ""
    act: str = "goto"
    forbid: tuple = ()
    vmax: tuple = (("*", 0.08),)
    clear: tuple = (("human", 0.10),)
    order: tuple = ()

    @property
    def key(self):
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))


def world():
    return {
        "bounds": [-0.23, 0.035, 0.36, 0.685],
        "stations": {"B": [-0.15, 0.35], "D": [0.29, 0.35],
                     "E": [0.25, 0.12], "G": [0.25, 0.60],
                     "P": [-0.12, 0.60], "T": [-0.12, 0.10]},
        "zones": {"bay4": [-0.035, 0.25, 0.14, 0.45],
                  "bay2": [-0.21, 0.49, -0.035, 0.65]},
        "start": [-0.15, 0.35], "height": 0.48,
        "margin": 0.015, "near_radius": 0.20, "gamma": 3.0,
        "dt": 0.02, "reach": 0.003,
    }


def compile_graph(g, w):
    """Typed, closed schema: unknown zones/objects/fields fail compilation."""
    if not isinstance(g, dict) or set(g) - {"goal", "after", "act", "forbid", "vmax", "clear", "order"}:
        raise ValueError("unknown contract fields")
    goal, act, after = g.get("goal", ""), g.get("act", "goto"), g.get("after", "")
    if act not in ("goto", "stop", "wait") or (act == "goto" and goal not in w["stations"]):
        raise ValueError("unknown goal")
    events = {"left:human:bay2"} | {"reach:" + s for s in w["stations"]}
    if after and after not in events:
        raise ValueError("unknown after event")
    forbid = tuple(sorted(set(g.get("forbid", []))))
    if any(z not in w["zones"] for z in forbid):
        raise ValueError("unknown forbidden region")
    v = {"*": 0.08, **g.get("vmax", {})}
    if any(k not in {"*", "near:human"} | set(w["zones"]) for k in v):
        raise ValueError("unknown speed key")
    clear = {"human": 0.10, **g.get("clear", {})}
    if set(clear) - {"human"}:
        raise ValueError("unknown person")
    for a in list(v.values()) + list(clear.values()):
        if not isinstance(a, (int, float)) or isinstance(a, bool) or not math.isfinite(a) or a <= 0:
            raise ValueError("limits must be finite and positive")
    order = tuple(sorted({tuple(p) for p in g.get("order", [])}))
    if any(len(p) != 2 or any(e not in events for e in p) for p in order):
        raise ValueError("unknown order event")
    return Contract(goal, after, act, forbid, tuple(sorted(v.items())), tuple(sorted(clear.items())), order)


def grammar_extract(text, w):
    """A fully matched benchmark grammar. Unsupported text never becomes motion."""
    t = text.lower().strip().replace("don't", "do not")
    t = re.sub(r"[.,!?]", "", t)
    t = re.sub(r"\s+", " ", t)
    t = t.replace("bay four", "bay 4").replace("bay two", "bay 2").replace("person", "human")
    if t in ("stop", "wait"):
        return compile_graph({"goal": "", "act": t}, w)
    g = {"goal": "", "forbid": [], "vmax": {}, "order": []}
    m = re.fullmatch(r"after the human leaves bay 2 (?:go|move) to station ([bdegpt])", t)
    if m:
        g.update(goal=m[1].upper(), after="left:human:bay2")
        return compile_graph(g, w)
    m = re.fullmatch(r"(?:go|move) to station ([bdegpt]) after (?:reaching|visiting) station ([bdegpt])", t)
    if m:
        g.update(goal=m[1].upper(), after="reach:" + m[2].upper())
        g["order"] = [[g["after"], "reach:" + g["goal"]]]
        return compile_graph(g, w)
    slow = t.startswith("slow down near the human and ")
    if slow:
        t = t[len("slow down near the human and "):]
        g["vmax"]["near:human"] = 0.025
    m = re.fullmatch(r"(?:go|move) to station ([bdegpt])(?: and (do not enter|do enter|avoid) bay ([24]))?", t)
    if not m:
        raise ValueError("unsupported command; use benchmark grammar or an explicitly configured LLM extractor")
    g["goal"] = m[1].upper()
    if m[2] in ("do not enter", "avoid"):
        g["forbid"] = ["bay" + m[3]]
    return compile_graph(g, w)


def meet(contracts):
    if not contracts:
        raise ValueError("empty meet")
    vkeys = set().union(*(dict(c.vmax) for c in contracts))
    ckeys = set().union(*(dict(c.clear) for c in contracts))
    v = {k: min(dict(c.vmax).get(k, dict(c.vmax)["*"]) for c in contracts) for k in vkeys}
    clear = {k: max(dict(c.clear).get(k, 0.0) for c in contracts) for k in ckeys}
    return {"forbid": sorted(set().union(*(c.forbid for c in contracts))),
            "vmax": v, "clear": clear,
            "order": sorted(set().union(*(c.order for c in contracts)))}


def has_cycle(pairs):
    graph = {}
    for a, b in pairs:
        graph.setdefault(a, []).append(b)
    visiting, seen = set(), set()
    def visit(a):
        if a in visiting:
            return True
        if a in seen:
            return False
        visiting.add(a)
        if any(visit(b) for b in graph.get(a, [])):
            return True
        visiting.remove(a)
        seen.add(a)
        return False
    return any(visit(a) for a in list(graph))


def probabilities(hypotheses, w, extractor=grammar_extract):
    if not hypotheses:
        return {}, {}, [0.0, 0.0, 1.0, 1.0]
    scores = np.array([float(h.get("score", 0.0)) for h in hypotheses])
    if not np.isfinite(scores).all():
        raise ValueError("ASR scores must be finite")
    weights = np.exp(scores - scores.max())
    weights /= weights.sum()
    masses, candidates, failed = {}, {}, 0.0
    for h, weight in zip(hypotheses, weights):
        try:
            c = extractor(h["text"], w)
            candidates[c.key] = c
            masses[c.key] = masses.get(c.key, 0.0) + float(weight)
        except (ValueError, KeyError, TypeError):
            failed += float(weight)
    total = sum(masses.values())
    if total:
        masses = {k: v / total for k, v in masses.items()}
    features = [float(scores.max()) / 20.0, max(masses.values(), default=0), failed,
                max(float(h.get("no_speech", 0.0)) for h in hypotheses)]
    return candidates, masses, features


class Calibrator:
    def __init__(self, model):
        self.model = model

    @staticmethod
    def fingerprint(profile):
        return hashlib.sha256((VERSION + "|grammar-v1|" + profile).encode()).hexdigest()

    @staticmethod
    def extractor_identity(extractor):
        if extractor is grammar_extract:return "grammar-v1"
        return "openai-compatible-v1|" + os.environ.get("SEMRTA_LLM_URL","") + "|" + os.environ.get("SEMRTA_LLM_MODEL","Qwen/Qwen3-8B")

    def distribution(self, hypotheses, w, extractor=grammar_extract):
        candidates, masses, features = probabilities(hypotheses, w, extractor)
        z = (np.asarray(features) - self.model["mean"]) / self.model["scale"]
        pbot = 1 / (1 + math.exp(-float(np.clip(np.dot(z, self.model["coef"]) + self.model["bias"], -30, 30))))
        if not masses:
            pbot = 1.0
        return candidates, {**{k: (1 - pbot) * v for k, v in masses.items()}, BOT: pbot}

    def select(self, hypotheses, w, profile, extractor=grammar_extract):
        if (self.model["fingerprint"] != self.fingerprint(profile) or
                self.model.get("extractor_identity","grammar-v1") != self.extractor_identity(extractor)):
            # No transfer of toy calibration to new ASR/LLM/model/room distributions.
            candidates, _, features = probabilities(hypotheses, w, extractor)
            missing = not candidates or features[2] > 1e-12
            return list(candidates.values()), missing, "UNCALIBRATED: all valid candidates retained"
        candidates, probs = self.distribution(hypotheses, w, extractor)
        selected = [c for k, c in candidates.items() if 1 - probs[k] <= self.model["q"] + 1e-12]
        missing = 1 - probs[BOT] <= self.model["q"] + 1e-12
        return selected, missing, self.model["scope"]

    @classmethod
    def fit(cls, train, calibration, w, alpha=0.10, profile="synthetic-replay-v1",extractor=grammar_extract):
        if not 0 < alpha < 1 or len(calibration) < 2:
            raise ValueError("invalid alpha or insufficient calibration data")
        if {x["group"] for x in train} & {x["group"] for x in calibration}:
            raise ValueError("training and calibration groups overlap")
        feats, labels = [], []
        for row in train:
            candidates, _, x = probabilities(row["hypotheses"], w,extractor)
            truth = compile_graph(row["truth_graph"],w) if "truth_graph" in row else grammar_extract(row["truth"], w)
            feats.append(x); labels.append(float(truth.key not in candidates))
        x, y = np.asarray(feats), np.asarray(labels)
        mean, scale = x.mean(0), np.maximum(x.std(0), 0.02)
        x = (x - mean) / scale
        coef, bias = np.zeros(x.shape[1]), 0.0
        for _ in range(900):
            pred = 1 / (1 + np.exp(-np.clip(x @ coef + bias, -30, 30)))
            coef -= 0.08 * ((x.T @ (pred - y)) / len(y) + 0.002 * coef)
            bias -= 0.08 * float(np.mean(pred - y))
        model = {"mean": mean.tolist(), "scale": scale.tolist(), "coef": coef.tolist(),
                 "bias": bias, "q": 1.0, "alpha": alpha, "n": len(calibration),
                 "fingerprint": cls.fingerprint(profile), "profile": profile,
                 "extractor_identity":cls.extractor_identity(extractor),
                 "scope": ("Synthetic replay calibration ONLY; no real-speech coverage claim" if profile.startswith("synthetic")
                           else "User-supplied calibration; coverage requires exchangeable inputs and fixed models")}
        cal = cls(model)
        scores = []
        for row in calibration:
            candidates, p = cal.distribution(row["hypotheses"], w,extractor)
            key = (compile_graph(row["truth_graph"],w) if "truth_graph" in row else grammar_extract(row["truth"], w)).key
            scores.append(1 - p[key if key in candidates else BOT])
        k = math.ceil((len(scores) + 1) * (1 - alpha))
        model["q"] = sorted(scores)[k - 1] if k <= len(scores) else 1.0
        return cal


def grow(rect, r):
    a,b,c,d = rect
    return [a-r,b-r,c+r,d+r]


def inside(p, rect):
    return rect[0] <= p[0] <= rect[2] and rect[1] <= p[1] <= rect[3]


def segment_hits(a, b, rect):
    lo, hi = 0.0, 1.0
    for j in range(2):
        delta = b[j] - a[j]
        if abs(delta) < 1e-12:
            if a[j] < rect[j] or a[j] > rect[j+2]:
                return False
        else:
            x, y = sorted(((rect[j]-a[j])/delta, (rect[j+2]-a[j])/delta))
            lo, hi = max(lo,x), min(hi,y)
            if lo > hi:
                return False
    return lo <= hi


def plan(start, goal, rects, bounds):
    if any(inside(start,r) or inside(goal,r) for r in rects) or not inside(goal,bounds):
        return None
    nodes = [list(start), list(goal)]
    for r in rects:
        a,b,c,d = grow(r, 0.002)
        nodes += [[a,b],[a,d],[c,b],[c,d]]
    nodes = [nodes[0], nodes[1]] + [p for p in nodes[2:] if inside(p,bounds) and not any(inside(p,r) for r in rects)]
    distance = {0:0}; previous = {}; queue = [(0,0)]
    while queue:
        cost,i = heapq.heappop(queue)
        if cost > distance[i] + 1e-12:
            continue
        if i == 1:
            path = [nodes[i]]
            while i:
                i = previous[i]; path.append(nodes[i])
            return path[::-1]
        for j,p in enumerate(nodes):
            if j==i or any(segment_hits(nodes[i],p,r) for r in rects):
                continue
            dc = cost + math.dist(nodes[i],p)
            if dc < distance.get(j,math.inf):
                distance[j]=dc; previous[j]=i;heapq.heappush(queue,(dc,j))
    return None


def qp2(nominal, rows, speed):
    """Closest point under a.u >= b and an inscribed 16-gon speed bound."""
    rows = [(np.asarray(a,dtype=float),float(b)) for a,b in rows]
    apothem = speed * math.cos(math.pi/16)
    for i in range(16):
        angle = 2*math.pi*i/16
        rows.append((-np.array([math.cos(angle),math.sin(angle)]),-apothem))
    if all(np.dot(a,nominal)>=b-1e-10 for a,b in rows):
        return np.array(nominal,dtype=float)
    choices = [np.array(nominal,dtype=float),np.zeros(2)]
    for a,b in rows:
        if np.dot(a,a)>1e-20:
            choices.append(nominal + a*(b-np.dot(a,nominal))/np.dot(a,a))
    for (a,b),(c,d) in itertools.combinations(rows,2):
        det = a[0]*c[1]-a[1]*c[0]
        if abs(det)>1e-12:
            choices.append(np.array([(b*c[1]-a[1]*d)/det,(a[0]*d-b*c[0])/det]))
    feasible = [u for u in choices if all(np.dot(a,u)>=b-1e-10 for a,b in rows)]
    return min(feasible,key=lambda u:np.dot(u-nominal,u-nominal)) if feasible else None


def rectangle_barrier(p, rect, r):
    near = np.clip(p,[rect[0],rect[1]],[rect[2],rect[3]])
    delta = p-near
    return float(np.dot(delta,delta)-r*r),2*delta


def person_at(t):
    # Explicit synthetic marker; there is no real-person sensing in this project.
    q0 = np.array([-0.12,0.57]); velocity = np.array([-0.035,0.035])
    if t < 2:
        return q0,np.zeros(2)
    if t < 5:
        return q0+velocity*(t-2),velocity
    return q0+3*velocity,np.zeros(2)


def filtered_velocity(p, nominal, safety, w, t, events):
    rows, hs = [], []
    cap = safety["vmax"]["*"]
    r, gamma, dt = w["margin"],w["gamma"],w["dt"]
    for z in safety["forbid"]:
        h,g = rectangle_barrier(p,w["zones"][z],r)
        if inside(p,w["zones"][z]):
            return np.zeros(2),cap,[-1.0],"inside forbidden region"
        rows.append((g,-gamma*max(h,0)));hs.append(h)
    for before,after in safety["order"]:
        if before not in events and after.startswith("reach:"):
            station = np.array(w["stations"][after.split(":")[1]])
            d = p-station;h=float(d@d-(w["reach"]+r)**2)
            rows.append((2*d,-gamma*max(h,0)));hs.append(h)
    q,qd = person_at(t)
    d = p-q;c=safety["clear"].get("human",0)
    if c:
        h=float(d@d-(c+r)**2);hs.append(h)
        rows.append((2*d,-gamma*h+2*float(d@qd)) if h>=0 else (d,0.0))
    for key,value in safety["vmax"].items():
        active = key=="*"
        if key in w["zones"]:
            h,_ = rectangle_barrier(p,w["zones"][key],r+cap*dt)
            active=h<=0
        elif key=="near:human":
            active=np.linalg.norm(d)<=w["near_radius"]+r+(cap+np.linalg.norm(qd))*dt
        if active:cap=min(cap,value)
    bounds=w["bounds"]
    rows += [(np.array([1,0]),-gamma*(p[0]-bounds[0])),
             (np.array([-1,0]),-gamma*(bounds[2]-p[0])),
             (np.array([0,1]),-gamma*(p[1]-bounds[1])),
             (np.array([0,-1]),-gamma*(bounds[3]-p[1]))]
    u=qp2(nominal,rows,cap)
    return (np.zeros(2),cap,hs,"infeasible: passive stop") if u is None else (u,cap,hs,"")


class Episode:
    def __init__(self,w,contracts,missing=False,method="semrta",truth=None):
        self.w=w;self.contracts=contracts;self.truth=truth;self.method=method
        self.p=np.array(w["start"],dtype=float);self.t=0.;self.events=set();self.trace=[]
        self.status="holding";self.question="";self.route=[];self.route_index=1
        self.goal="";self.safety=None;self.max_speed=0.;self.violations=[];self.waited=0.
        self.clearance_min=math.inf;self.barrier_min=math.inf
        self._configure(missing)

    def _configure(self,missing):
        if missing or not self.contracts:
            self.status="clarify";self.question="The intended reading may be missing. Please repeat the full command.";return
        if self.method=="collapse" and len(self.contracts)>1:
            self.status="clarify";self.question="Choose one full interpretation before proceeding.";return
        self.safety=meet(self.contracts)
        if has_cycle(self.safety["order"]) or any(not b.startswith("reach:") and a not in self.events for a,b in self.safety["order"]):
            self.status="clarify";self.question="The requested event order conflicts. Please clarify.";return
        goals={(c.act,c.goal,c.after) for c in self.contracts}
        if len(goals)>1:
            self.status="clarify"
            destinations=sorted({c.goal for c in self.contracts})
            self.question=("Which destination/event did you mean? " + " or ".join(destinations)
                           if len(destinations)>1 else "The readings disagree on action or event order. Please repeat the full command.")
            return
        c=self.contracts[0];self.goal=c.goal
        if c.act in ("stop","wait"):
            self.status=c.act;return
        if c.after and c.after not in self.events:
            self.status="waiting";return
        rects=[grow(self.w["zones"][z],self.w["margin"]) for z in self.safety["forbid"]]
        self.route=plan(self.p,self.w["stations"][self.goal],rects,self.w["bounds"]) or []
        if not self.route:
            self.status="clarify";self.question="No route satisfies all retained safety constraints.";return
        self.route_index=1;self.status="running"

    def step(self):
        dt=self.w["dt"];q,qd=person_at(self.t)
        if not inside(q,self.w["zones"]["bay2"]):self.events.add("left:human:bay2")
        for s,xy in self.w["stations"].items():
            if np.linalg.norm(self.p-xy)<=self.w["reach"]:self.events.add("reach:"+s)
        if self.status=="waiting":
            self.waited+=dt
            if self.contracts[0].after in self.events:self._configure(False)
        nominal=np.zeros(2)
        if self.status=="running":
            target=np.array(self.route[self.route_index]);d=target-self.p;dist=np.linalg.norm(d)
            if dist<0.003:
                if self.route_index<len(self.route)-1:self.route_index+=1
                else:self.status="arrived";self.events.add("reach:"+self.goal)
            if self.status=="running":
                d=np.array(self.route[self.route_index])-self.p;dist=np.linalg.norm(d)
                nominal=d/max(dist,1e-12)*min(self.safety["vmax"]["*"]*math.cos(math.pi/16),dist/dt)
        cap=0.08;hs=[];reason="";u=np.zeros(2)
        if self.safety and self.status in ("running","waiting","wait","stop","arrived"):
            u,cap,hs,reason=filtered_velocity(self.p,nominal,self.safety,self.w,self.t,self.events)
        old=self.p.copy();self.p=self.p+u*dt
        self.max_speed=max(self.max_speed,float(np.linalg.norm(u)))
        self.clearance_min=min(self.clearance_min,float(np.linalg.norm(self.p-q)))
        if hs:self.barrier_min=min(self.barrier_min,min(hs))
        if self.truth:
            for z in self.truth.forbid:
                if segment_hits(old,self.p,self.w["zones"][z]):self.violations.append("forbidden:"+z)
            truecap=dict(self.truth.vmax)["*"]
            if "near:human" in dict(self.truth.vmax) and np.linalg.norm(old-q)<=self.w["near_radius"]:
                truecap=min(truecap,dict(self.truth.vmax)["near:human"])
            if np.linalg.norm(u)>truecap+1e-8:self.violations.append("speed")
            c=dict(self.truth.clear).get("human",0.)
            if np.linalg.norm(old-q)<c and np.dot(old-q,u)<-1e-10:self.violations.append("passive-clearance")
            if self.goal and np.linalg.norm(self.p-self.w["stations"][self.goal])<=self.w["reach"]:
                if self.truth.after and self.truth.after not in self.events:self.violations.append("event-order")
                if self.goal!=self.truth.goal:self.violations.append("wrong-goal")
        self.trace.append({"t":self.t,"x":float(self.p[0]),"z":float(self.p[1]),
                           "vx":float(u[0]),"vz":float(u[1]),"speed":float(np.linalg.norm(u)),
                           "cap":cap,"status":self.status,"reason":reason})
        self.t+=dt
        return self.status

    def summary(self):
        return {"status":self.status,"goal":self.goal,"duration":self.t,
                "violations":sorted(set(self.violations)),"max_speed":self.max_speed,
                "minimum_person_distance":None if not math.isfinite(self.clearance_min) else self.clearance_min,
                "minimum_barrier":None if not math.isfinite(self.barrier_min) else self.barrier_min,
                "waiting_seconds":self.waited,"question":self.question}
