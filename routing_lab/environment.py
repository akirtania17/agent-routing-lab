"""Environment: agents, fleets, task stream, success model, and the episode runner.

The episode runner is the single source of truth for how cost/latency/success accrue,
so every router is scored under identical mechanics. Routers differ ONLY in rank().
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass
class Agent:
    name: str
    cost: float                 # $ per attempt (observable to routers)
    latency: float              # s per attempt (observable)
    competence: np.ndarray      # HIDDEN true skill in [0,1] per domain


# ----------------------------- fleets --------------------------------------- #
def _gapped(cfg, rng):
    D = cfg.domains
    base = [
        Agent("cheap-fast", 0.05, 0.4, np.full(D, 0.45)),
        Agent("mid",        0.30, 0.9, np.full(D, 0.65)),
        Agent("frontier",   2.00, 2.2, np.full(D, 0.90)),
    ]
    for d in range(D):
        c = np.full(D, 0.30); c[d] = 0.95
        base.append(Agent(f"spec-{d}", 0.20, 0.7, c))
    return base


def _matched(cfg, rng):
    D = cfg.domains
    agents = []
    for d in range(D):
        c = np.full(D, 0.62); c[d] = 0.70
        agents.append(Agent(f"a-cheap{d}", 0.08, 0.5, c))
    agents += [
        Agent("b-mid",   0.25, 0.9, np.full(D, 0.68)),
        Agent("c-strong",0.90, 1.6, np.full(D, 0.76)),
        Agent("a-cheap-g",0.10, 0.6, np.full(D, 0.66)),
    ]
    return agents


def _scalable(cfg, rng):
    D = cfg.domains
    agents = [
        Agent("cheap1", 0.05, 0.4, np.full(D, 0.48)),
        Agent("cheap2", 0.08, 0.5, np.full(D, 0.52)),
        Agent("frontier", 2.0, 2.2, np.full(D, 0.90)),
    ]
    while len(agents) < cfg.fleet.n_agents:
        d = len(agents) % D
        comp = np.full(D, 0.30) + rng.normal(0, 0.03, D)
        comp[d] = 0.93 + rng.normal(0, 0.02)
        cost = 0.15 + 0.10 * rng.random()
        agents.append(Agent(f"spec{len(agents)}-{d}", float(cost), 0.7, np.clip(comp, 0, 1)))
    return agents[:cfg.fleet.n_agents]


def _custom(cfg, rng):
    out = []
    for a in cfg.fleet.custom_agents:
        out.append(Agent(a["name"], float(a["cost"]), float(a["latency"]),
                         np.array(a["competence"], dtype=float)))
    if not out:
        raise ValueError("fleet.type='custom' but custom_agents is empty")
    return out


def make_fleet(cfg, rng):
    return {"gapped": _gapped, "matched": _matched,
            "scalable": _scalable, "custom": _custom}[cfg.fleet.type](cfg, rng)


# ----------------------------- tasks ---------------------------------------- #
def sample_task(cfg, rng):
    domain = int(rng.integers(0, cfg.domains))
    diff = float(np.clip(rng.beta(cfg.tasks.difficulty_alpha, cfg.tasks.difficulty_beta),
                         0.02, 0.98))
    diff_est = float(np.clip(diff + rng.normal(0, cfg.tasks.diff_noise), 0.0, 1.0))
    return {"domain": domain, "difficulty": diff, "diff_est": diff_est}


def true_success_prob(cfg, agent, task):
    z = cfg.env.success_slope * (agent.competence[task["domain"]] - task["difficulty"])
    return 1.0 / (1.0 + np.exp(-z))


def context(cfg, task):
    x = np.zeros(2 + cfg.domains)
    x[0] = 1.0
    x[1] = task["diff_est"]
    x[2 + task["domain"]] = 1.0
    return x


# ----------------------------- episode -------------------------------------- #
def run_episode(cfg, router, fleet, tasks, rng, drift_rng=None):
    """Returns dict of aggregate metrics. Applies drift + per-route tax if configured."""
    rc = getattr(router, "route_cost", 0.0)
    rl = getattr(router, "route_lat", 0.0)
    drift = cfg.env.drift
    # working copies so true competence can drift without touching the base fleet
    work = [Agent(a.name, a.cost, a.latency, a.competence.copy()) for a in fleet]

    tot_cost = tot_lat = success_ct = 0.0
    for ti, t in enumerate(tasks):
        if drift.enabled and ti > 0 and ti % drift.every == 0 and drift_rng is not None:
            for a in work:
                a.competence = np.clip(
                    a.competence + drift_rng.normal(0, drift.sigma, cfg.domains), 0, 1)
        order = router.rank(t)
        task_cost = 0.0
        solved = False
        for attempt_no, idx in enumerate(order[:cfg.max_attempts]):
            a = work[idx]
            tot_cost += rc
            tot_lat += rl
            ok = rng.random() < true_success_prob(cfg, a, t)
            task_cost += a.cost
            tot_lat += a.latency
            router.observe(t, idx, ok, a.cost, attempt_no)
            if ok:
                solved = True
                break
        tot_cost += task_cost
        router.end_task(task_cost)
        success_ct += 1.0 if solved else 0.0

    n = len(tasks)
    return {
        "success_rate": success_ct / n,
        "total_cost": tot_cost,
        "cost_per_success": tot_cost / max(success_ct, 1e-9),
        "mean_latency": tot_lat / n,
    }
