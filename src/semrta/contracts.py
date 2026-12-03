"""Strict task contracts. No ground-truth labels are used by the parser."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import json
import re

STATIONS = ("B", "D", "E", "G", "P", "T")
WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6"}

@dataclass(frozen=True)
class Contract:
    goal: str
    forbidden: tuple[str, ...] = ()
    speed: float = 1.0
    near_speed: float = 1.0
    clearance: float = 0.35
    after_person: bool = False

    def __post_init__(self):
        if self.goal not in STATIONS:
            raise ValueError("unknown station")
        if not isinstance(self.after_person, bool):
            raise ValueError("after_person must be Boolean")
        if any(z not in ("bay2", "bay4") for z in self.forbidden):
            raise ValueError("unknown zone")
        if len(set(self.forbidden)) != len(self.forbidden):
            raise ValueError("duplicate zone")
        for value in (self.speed, self.near_speed, self.clearance):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("numeric field has invalid type")
            if not 0.05 <= value <= 3.0:
                raise ValueError("numeric field out of range")

    def to_dict(self):
        d = asdict(self)
        d["forbidden"] = list(self.forbidden)
        return d

    @classmethod
    def from_dict(cls, d):
        allowed = set(cls.__dataclass_fields__)
        if not isinstance(d, dict) or set(d) - allowed or "goal" not in d:
            raise ValueError("invalid contract schema")
        d = dict(d)
        if "forbidden" in d:
            if not isinstance(d["forbidden"], (list, tuple)):
                raise ValueError("forbidden must be a list")
            d["forbidden"] = tuple(sorted(d["forbidden"]))
        return cls(**d)

    def key(self):
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


def meet(contracts):
    """Conjunction of safety fields. Goal agreement is checked separately."""
    if not contracts:
        raise ValueError("empty meet")
    return Contract(
        goal=contracts[0].goal,
        forbidden=tuple(sorted(set().union(*(set(c.forbidden) for c in contracts)))),
        speed=min(c.speed for c in contracts),
        near_speed=min(c.near_speed for c in contracts),
        clearance=max(c.clearance for c in contracts),
        after_person=any(c.after_person for c in contracts),
    )


def render(c, template=0):
    verbs = ("Go to station", "Move to station", "Navigate to station", "Proceed to station")
    text = f"{verbs[template % len(verbs)]} {c.goal}"
    for zone in c.forbidden:
        text += f" and do not enter bay {zone[-1]}"
    if c.speed < 1.0:
        text += f" and keep speed below {c.speed:.2f} meters per second"
    if c.near_speed < 1.0:
        text += f" and slow down to {c.near_speed:.2f} meters per second near the person"
    if c.clearance > 0.35:
        text += f" and keep {c.clearance:.2f} meters away from the person"
    if c.after_person:
        text += " after the person leaves bay 2"
    return text + "."


def parse(text):
    """A deliberately bounded grammar, not an LLM or unrestricted NLP system.

    Rejects unconsumed text, preventing silent loss of unknown constraints.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    t = text.lower().strip().rstrip(".!?")
    t = t.replace(",", "").replace("don't", "do not").replace("don’t", "do not")
    for word, digit in WORDS.items():
        t = re.sub(rf"\b{word}\b", digit, t)
    t = re.sub(r"\s+", " ", t)
    m = re.match(r"(?:go|move|navigate|proceed) to station ([bdegpt])\b", t)
    if not m:
        raise ValueError("unsupported command prefix")
    goal = m.group(1).upper()
    t = t[m.end():]
    fields = {"forbidden": [], "speed": 1.0, "near_speed": 1.0, "clearance": 0.35, "after_person": False}
    patterns = [
        (r" and (?:do not enter|avoid) bay ([24])", "forbidden"),
        (r" and keep speed below ([0-9.]+) meters per second", "speed"),
        (r" and slow down to ([0-9.]+) meters per second near the (?:person|human)", "near_speed"),
        (r" and keep ([0-9.]+) meters away from the (?:person|human)", "clearance"),
        (r" after the (?:person|human) leaves bay 2", "after_person"),
    ]
    while t:
        for pattern, name in patterns:
            m = re.match(pattern, t)
            if m:
                if name == "forbidden":
                    fields[name].append("bay" + m.group(1))
                elif name == "after_person":
                    fields[name] = True
                else:
                    fields[name] = float(m.group(1))
                t = t[m.end():]
                break
        else:
            raise ValueError(f"unsupported clause: {t!r}")
    fields["forbidden"] = tuple(sorted(set(fields["forbidden"])))
    return Contract(goal=goal, **fields)
