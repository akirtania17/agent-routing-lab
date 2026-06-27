"""Metric helpers shared by experiments."""
from __future__ import annotations
import numpy as np


def frontier_points(pts):
    """Sort (success_rate, cost_per_success) points by reliability."""
    return sorted(pts, key=lambda p: p[0])


def ceiling(pts):
    return max(p[0] for p in pts)


def cost_at_reliability(pts, target):
    """Interpolate cost/success at a target reliability; None if out of range."""
    pts = frontier_points(pts)
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    if target < min(xs) or target > max(xs):
        return None
    return float(np.interp(target, xs, ys))


def iso_edge(engine_pts, base_pts, target=None):
    """Engine's cost edge vs baseline at a matched reliability.
    If target is None, uses the midpoint of the overlapping reliability range.
    Returns (target_reliability, edge_fraction) where positive => engine cheaper."""
    e = frontier_points(engine_pts); b = frontier_points(base_pts)
    lo = max(e[0][0], b[0][0]); hi = min(e[-1][0], b[-1][0])
    if hi <= lo:
        return None, None
    tgt = target if (target is not None and lo <= target <= hi) else 0.5 * (lo + hi)
    ce = cost_at_reliability(e, tgt); cb = cost_at_reliability(b, tgt)
    if ce is None or cb is None:
        return tgt, None
    return tgt, (cb - ce) / cb


def mean_over_seeds(values):
    return float(np.mean(values))
