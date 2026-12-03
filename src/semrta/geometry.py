"""Small 2-D planner and exact active-set projection for a disk/halfplanes QP."""
from __future__ import annotations
import heapq
import itertools
import math
import numpy as np

def rect_contains(p, rect, margin=0.):
    x0, x1, y0, y1 = rect
    return x0-margin <= p[0] <= x1+margin and y0-margin <= p[1] <= y1+margin

def rect_distance_gradient(p, rect):
    x0, x1, y0, y1 = rect
    nearest = np.array([np.clip(p[0], x0, x1), np.clip(p[1], y0, y1)])
    delta = np.asarray(p)-nearest
    d = float(np.linalg.norm(delta))
    if d > 1e-10:
        return d, delta/d
    # Signed distance in the interior; used only for recovery/failure telemetry.
    choices = [(p[0]-x0, [-1., 0.]), (x1-p[0], [1., 0.]),
               (p[1]-y0, [0., -1.]), (y1-p[1], [0., 1.])]
    distance, gradient = min(choices, key=lambda x: x[0])
    return -float(distance), np.array(gradient)

def segment_hits_rect(a, b, rect, margin=0.):
    x0, x1, y0, y1 = rect
    lo, hi = 0., 1.
    for start, end, lower, upper in [(a[0], b[0], x0-margin, x1+margin),
                                      (a[1], b[1], y0-margin, y1+margin)]:
        delta = end-start
        if abs(delta) < 1e-12:
            if start < lower or start > upper:
                return False
        else:
            t0, t1 = (lower-start)/delta, (upper-start)/delta
            lo, hi = max(lo, min(t0, t1)), min(hi, max(t0, t1))
            if lo > hi:
                return False
    return True

def plan(start, goal, world, forbidden, margin=0., resolution=.25):
    rects = [world["zones"][z] for z in forbidden]
    if any(rect_contains(start, r, margin) or rect_contains(goal, r, margin) for r in rects):
        return None
    if not any(segment_hits_rect(start, goal, r, margin) for r in rects):
        return [np.array(goal, dtype=float)]
    x0, x1, y0, y1 = world["bounds"]
    def grid(p):
        return (round((p[0]-x0)/resolution), round((p[1]-y0)/resolution))
    def point(v):
        return np.array([x0+v[0]*resolution, y0+v[1]*resolution])
    source, target = grid(start), grid(goal)
    pending, costs, parent = [(0., source)], {source: 0.}, {}
    while pending:
        _, node = heapq.heappop(pending)
        if node == target:
            nodes = [node]
            while nodes[-1] in parent:
                nodes.append(parent[nodes[-1]])
            raw = [np.array(start)] + [point(n) for n in reversed(nodes)] + [np.array(goal)]
            # Greedy line-of-sight shortening with exact rectangle intersection.
            result, i = [], 0
            while i < len(raw)-1:
                j = len(raw)-1
                while j > i+1 and any(segment_hits_rect(raw[i], raw[j], r, margin) for r in rects):
                    j -= 1
                result.append(raw[j])
                i = j
            return result
        p = point(node)
        for dx, dy in itertools.product((-1, 0, 1), repeat=2):
            if dx == dy == 0:
                continue
            nxt = (node[0]+dx, node[1]+dy)
            q = point(nxt)
            if not (x0+.02 <= q[0] <= x1-.02 and y0+.02 <= q[1] <= y1-.02):
                continue
            if any(segment_hits_rect(p, q, r, margin) for r in rects):
                continue
            cost = costs[node]+math.hypot(dx, dy)
            if cost < costs.get(nxt, float("inf")):
                costs[nxt], parent[nxt] = cost, node
                heapq.heappush(pending, (cost+math.dist(nxt, target), nxt))
    return None

def project_velocity(desired, constraints, cap):
    """Minimize ||u-desired||^2 with a.u >= b and ||u|| <= cap.

    Enumerating interior, line, line-line, circle, and line-circle optima is
    sufficient in 2D. Returns (velocity, feasible). No iterative solver tolerance.
    """
    desired = np.asarray(desired, dtype=float)
    cap = max(0., float(cap))
    if constraints:
        a = np.array([c[0] for c in constraints], dtype=float)
        b = np.array([c[1] for c in constraints], dtype=float)
    else:
        a, b = np.empty((0, 2)), np.empty(0)
    def feasible(u):
        return np.dot(u, u) <= cap*cap+1e-9 and bool(np.all(a@u >= b-1e-9))
    if feasible(desired):
        return desired.copy(), True
    norm = float(np.linalg.norm(desired))
    pool = [np.zeros(2), desired*min(1., cap/max(norm, 1e-12))]
    for normal, boundary in zip(a, b):
        norm2 = float(normal@normal)
        if norm2 < 1e-14:
            continue
        pool.append(desired+normal*(boundary-normal@desired)/norm2)
        center = normal*boundary/norm2
        rad2 = cap*cap-float(center@center)
        if rad2 >= -1e-10:
            tangent = np.array([-normal[1], normal[0]])/math.sqrt(norm2)
            offset = tangent*math.sqrt(max(0., rad2))
            pool.extend([center+offset, center-offset])
    for i in range(len(a)):
        for j in range(i):
            det = a[i, 0]*a[j, 1]-a[i, 1]*a[j, 0]
            if abs(det) > 1e-10:
                pool.append(np.array([(b[i]*a[j, 1]-a[i, 1]*b[j])/det,
                                      (a[i, 0]*b[j]-b[i]*a[j, 0])/det]))
    good = [u for u in pool if feasible(u)]
    if not good:
        return np.zeros(2), False
    return min(good, key=lambda u: float(np.sum((u-desired)**2))), True
