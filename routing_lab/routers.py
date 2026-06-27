"""Routers. Each exposes rank(task) -> ordered agent indices; the harness runs them
under a uniform cascade. observe()/end_task() receive feedback. Add a router by
writing a class and registering it in REGISTRY.
"""
from __future__ import annotations
import numpy as np
from .environment import context, true_success_prob


class Router:
    name = "base"
    route_cost = 0.0
    route_lat = 0.0
    def __init__(self, cfg, fleet): self.cfg = cfg; self.fleet = fleet
    def rank(self, task): raise NotImplementedError
    def observe(self, task, agent_idx, success, cost, attempt_no): pass
    def end_task(self, task_cost): pass


# ----------------------------- baselines ------------------------------------ #
class AlwaysCheapest(Router):
    name = "always-cheapest"
    def rank(self, task): return list(np.argsort([a.cost for a in self.fleet]))


class AlwaysFrontier(Router):
    name = "always-frontier"
    def rank(self, task): return list(np.argsort([-a.cost for a in self.fleet]))


class RandomRouter(Router):
    name = "random"
    def __init__(self, cfg, fleet, rng): super().__init__(cfg, fleet); self.rng = rng
    def rank(self, task):
        idx = np.arange(len(self.fleet)); self.rng.shuffle(idx); return list(idx)


class StaticThreshold(Router):
    name = "static-threshold"
    def __init__(self, cfg, fleet, thr=0.5): super().__init__(cfg, fleet); self.thr = thr
    def rank(self, task):
        order = list(np.argsort([a.cost for a in self.fleet]))
        return order[::-1] if task["diff_est"] >= self.thr else order


class Oracle(Router):
    """Reference: knows TRUE success probs; greedy on (success - lam*cost)."""
    name = "oracle"
    def __init__(self, cfg, fleet, lam=1.2): super().__init__(cfg, fleet); self.lam = lam
    def rank(self, task):
        s = [true_success_prob(self.cfg, a, task) - self.lam * a.cost for a in self.fleet]
        return list(np.argsort(s)[::-1])


# ----------------------------- orchestrators -------------------------------- #
def advertised(cfg, fleet, rng):
    return [np.clip(a.competence + rng.normal(0, cfg.description_noise, cfg.domains), 0, 1)
            for a in fleet]


class LLMOrchestrator(Router):
    """Routes on ADVERTISED specs; cost-aware; no learning. Pays the per-route tax."""
    name = "llm-orchestrator"
    def __init__(self, cfg, fleet, adv, rng):
        super().__init__(cfg, fleet)
        self.adv = adv; self.rng = rng
        self.mu = cfg.params.mu; self.domain_err = cfg.params.domain_err
        self.route_cost = cfg.env.route_cost; self.route_lat = cfg.env.route_latency
    def _domain(self, task):
        if self.rng.random() < self.domain_err:
            return int(self.rng.integers(0, self.cfg.domains))
        return task["domain"]
    def _p(self, comp, d, diff):
        return 1.0 / (1.0 + np.exp(-self.cfg.env.success_slope * (comp[d] - diff)))
    def rank(self, task):
        d = self._domain(task); diff = task["diff_est"]
        s = [self._p(self.adv[i], d, diff) - self.mu * self.fleet[i].cost
             for i in range(len(self.fleet))]
        return list(np.argsort(s)[::-1])


class OrchestratorMemory(LLMOrchestrator):
    """Orchestrator + outcome feedback (blend advertised prior with realized posterior).
    Learning, but no principled exploration and no hard cost dual. The realistic rival."""
    name = "orch+memory"
    def __init__(self, cfg, fleet, adv, rng):
        super().__init__(cfg, fleet, adv, rng)
        n = len(fleet); D = cfg.domains
        self.succ = np.zeros((n, D)); self.att = np.zeros((n, D))
        self.prior_p = np.array([[self._p(adv[i], k, 0.5) for k in range(D)]
                                 for i in range(n)])
        self.ps = cfg.params.prior_strength
    def _blend(self, i, d):
        return (self.succ[i, d] + self.ps * self.prior_p[i, d]) / (self.att[i, d] + self.ps)
    def rank(self, task):
        d = self._domain(task)
        s = [self._blend(i, d) - self.mu * self.fleet[i].cost
             for i in range(len(self.fleet))]
        return list(np.argsort(s)[::-1])
    def observe(self, task, agent_idx, success, cost, attempt_no):
        d = task["domain"]
        self.att[agent_idx, d] += 1; self.succ[agent_idx, d] += float(success)


# ----------------------------- the engine ----------------------------------- #
class AmalgamEngine(Router):
    """LinUCB success model + Lagrangian cost dual + cascade. Routing ~free."""
    name = "amalgam-engine"
    def __init__(self, cfg, fleet, budget=None):
        super().__init__(cfg, fleet)
        n = len(fleet); d = 2 + cfg.domains
        self.A = [np.eye(d) * cfg.params.reg for _ in range(n)]
        self.b = [np.zeros(d) for _ in range(n)]
        self.alpha = cfg.params.alpha
        self.eta = cfg.params.eta
        self.budget = cfg.params.budget if budget is None else budget
        self.lam = 1.0
    def _ucb(self, i, x):
        Ainv = np.linalg.inv(self.A[i])
        mean = float(np.clip((Ainv @ self.b[i]) @ x, 0.0, 1.0))
        bonus = self.alpha * float(np.sqrt(max(x @ Ainv @ x, 0.0)))
        return mean + bonus
    def rank(self, task):
        x = context(self.cfg, task)
        s = [self._ucb(i, x) - self.lam * self.fleet[i].cost for i in range(len(self.fleet))]
        return list(np.argsort(s)[::-1])
    def observe(self, task, agent_idx, success, cost, attempt_no):
        x = context(self.cfg, task)
        self.A[agent_idx] += np.outer(x, x)
        self.b[agent_idx] += float(success) * x
    def end_task(self, task_cost):
        self.lam = max(0.0, self.lam + self.eta * (task_cost - self.budget))


class ForgetfulEngine(AmalgamEngine):
    """Amalgam + exponential forgetting -> re-adapts under non-stationarity."""
    name = "engine+forget"
    def __init__(self, cfg, fleet, budget=None):
        super().__init__(cfg, fleet, budget)
        self.gamma = cfg.params.gamma
    def observe(self, task, agent_idx, success, cost, attempt_no):
        x = context(self.cfg, task)
        self.A[agent_idx] = self.gamma * self.A[agent_idx] + np.outer(x, x)
        self.b[agent_idx] = self.gamma * self.b[agent_idx] + float(success) * x


REGISTRY = {
    "always-cheapest": AlwaysCheapest,
    "always-frontier": AlwaysFrontier,
    "random": RandomRouter,
    "static-threshold": StaticThreshold,
    "oracle": Oracle,
    "llm-orchestrator": LLMOrchestrator,
    "orch+memory": OrchestratorMemory,
    "amalgam-engine": AmalgamEngine,
    "engine+forget": ForgetfulEngine,
}

_NEEDS_ADV = {"llm-orchestrator", "orch+memory"}
_NEEDS_RNG = {"random"}


def build_router(name, cfg, fleet, seed, adv=None, budget=None):
    """Construct a router by name with the right dependencies."""
    rng = np.random.default_rng(300 + seed)
    if name in _NEEDS_ADV:
        return REGISTRY[name](cfg, fleet, adv, rng)
    if name in _NEEDS_RNG:
        return REGISTRY[name](cfg, fleet, rng)
    if name in ("amalgam-engine", "engine+forget"):
        return REGISTRY[name](cfg, fleet, budget=budget)
    return REGISTRY[name](cfg, fleet)
