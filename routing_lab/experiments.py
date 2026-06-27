"""Experiments. Each takes a Config and returns a structured results dict that
report.py knows how to print/save/plot. All randomness flows from cfg.seeds.
"""
from __future__ import annotations
import copy
import numpy as np

from .environment import make_fleet, sample_task, run_episode
from .routers import build_router, advertised
from .metrics import iso_edge, ceiling, cost_at_reliability, frontier_points


def _episode_for(cfg, name, seed, budget=None, mu=None):
    """Run one router on one seed; return its aggregate metrics dict."""
    c = cfg
    if mu is not None:                       # override orchestrator cost knob
        c = copy.deepcopy(cfg); c.params.mu = mu
    fleet = make_fleet(c, np.random.default_rng(1000 + seed))
    adv_rng = np.random.default_rng(900 + seed)
    adv = advertised(c, fleet, adv_rng)
    task_rng = np.random.default_rng(seed)
    tasks = [sample_task(c, task_rng) for _ in range(c.horizon)]
    env_rng = np.random.default_rng(7777 + seed)
    drift_rng = np.random.default_rng(55 + seed)
    router = build_router(name, c, fleet, seed, adv=adv, budget=budget)
    return run_episode(c, router, fleet, tasks, env_rng, drift_rng)


def _avg(cfg, name, budget=None, mu=None, keys=("success_rate", "cost_per_success",
                                                "total_cost", "mean_latency")):
    acc = {k: [] for k in keys}
    for s in range(cfg.seeds):
        r = _episode_for(cfg, name, s, budget=budget, mu=mu)
        for k in keys:
            acc[k].append(r[k])
    return {k: float(np.mean(v)) for k, v in acc.items()}


# ----------------------------- compare -------------------------------------- #
def run_compare(cfg):
    rows = {}
    for name in cfg.routers:
        rows[name] = _avg(cfg, name)
    return {"type": "compare", "rows": rows}


# ----------------------------- frontier ------------------------------------- #
def _engine_frontier(cfg, name):
    out = []
    for b in cfg.experiment.engine_budgets:
        a = _avg(cfg, name, budget=b)
        out.append((a["success_rate"], a["cost_per_success"]))
    return out


def _orch_frontier(cfg, name):
    out = []
    for m in cfg.experiment.orch_mus:
        a = _avg(cfg, name, mu=m)
        out.append((a["success_rate"], a["cost_per_success"]))
    return out


def _frontier_for(cfg, name):
    if name in ("amalgam-engine", "engine+forget"):
        return _engine_frontier(cfg, name)
    if name in ("llm-orchestrator", "orch+memory"):
        return _orch_frontier(cfg, name)
    # knob-less routers: a single point
    a = _avg(cfg, name)
    return [(a["success_rate"], a["cost_per_success"])]


def run_frontier(cfg):
    eng = cfg.experiment.sweep_engine
    base = cfg.experiment.sweep_baseline
    fe = _frontier_for(cfg, eng)
    fb = _frontier_for(cfg, base)
    iso = {}
    for t in cfg.experiment.iso_targets:
        tgt, edge = iso_edge(fe, fb, target=t)
        iso[t] = {"target": tgt, "edge": edge}
    return {"type": "frontier", "engine": eng, "baseline": base,
            "engine_frontier": fe, "baseline_frontier": fb,
            "engine_ceiling": ceiling(fe), "baseline_ceiling": ceiling(fb),
            "iso": iso}


# ----------------------------- sweeps --------------------------------------- #
def _edge_at_overlap(cfg, fe, fb):
    """Edge at midpoint of overlap + ceiling gap (pts)."""
    tgt, edge = iso_edge(fe, fb)
    gap = ceiling(fe) - ceiling(fb)
    return tgt, edge, gap


def run_scale_sweep(cfg):
    eng, base = cfg.experiment.sweep_engine, cfg.experiment.sweep_baseline
    out = []
    for n in cfg.experiment.scale_grid:
        c = copy.deepcopy(cfg); c.fleet.type = "scalable"; c.fleet.n_agents = n
        fe = _frontier_for(c, eng); fb = _frontier_for(c, base)
        tgt, edge, gap = _edge_at_overlap(c, fe, fb)
        out.append({"x": n, "edge": edge, "ceiling_gap": gap, "iso_target": tgt})
    return {"type": "scale_sweep", "engine": eng, "baseline": base,
            "xlabel": "fleet size (agents)", "points": out}


def run_drift_sweep(cfg):
    eng, base = cfg.experiment.sweep_engine, cfg.experiment.sweep_baseline
    out = []
    for sigma in cfg.experiment.drift_grid:
        c = copy.deepcopy(cfg)
        c.env.drift.enabled = sigma > 0
        c.env.drift.sigma = sigma
        fe = _frontier_for(c, eng); fb = _frontier_for(c, base)
        tgt, edge, gap = _edge_at_overlap(c, fe, fb)
        out.append({"x": sigma, "edge": edge, "ceiling_gap": gap, "iso_target": tgt})
    return {"type": "drift_sweep", "engine": eng, "baseline": base,
            "xlabel": "drift severity (sigma)", "points": out}


def run_noise_sweep(cfg):
    eng, base = cfg.experiment.sweep_engine, cfg.experiment.sweep_baseline
    out = []
    for dn in cfg.experiment.noise_grid:
        c = copy.deepcopy(cfg); c.description_noise = dn
        fe = _frontier_for(c, eng); fb = _frontier_for(c, base)
        tgt, edge, gap = _edge_at_overlap(c, fe, fb)
        out.append({"x": dn, "edge": edge, "ceiling_gap": gap, "iso_target": tgt})
    return {"type": "noise_sweep", "engine": eng, "baseline": base,
            "xlabel": "description noise", "points": out}


DISPATCH = {
    "compare": run_compare,
    "frontier": run_frontier,
    "scale_sweep": run_scale_sweep,
    "drift_sweep": run_drift_sweep,
    "noise_sweep": run_noise_sweep,
}


def run_experiment(cfg):
    if cfg.experiment.type not in DISPATCH:
        raise ValueError(f"unknown experiment type: {cfg.experiment.type}")
    return DISPATCH[cfg.experiment.type](cfg)
