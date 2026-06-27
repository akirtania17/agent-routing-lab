"""
The company-viability experiment: transient dynamics, not steady state.

Three questions that decide whether the edge can be a business:

  Q1 COLD-START: on a fresh deployment the engine starts ignorant while the
     orchestrator works zero-shot from specs. For how long is the engine WORSE
     than the incumbent? (That window is your pilot-failure risk.)

  Q2 WARM-START: if we seed the bandit with the orchestrator's spec-based priors
     (the hybrid architecture), does the cold-start penalty disappear -> engine
     >= incumbent from ~task zero?

  Q3 CROSS-FLEET TRANSFER (the moat test): the identity-indexed engine learns
     per-agent-slot, so it CANNOT transfer across fleets (agent 3 in fleet A is a
     different agent in fleet B) -> every deployment is an independent cold-start
     -> NO data flywheel. A FEATURE-based engine learns success ~ f(agent specs,
     task) and CAN transfer. We train it across many fleets, then test whether a
     held-out fleet onboards faster. If yes: the flywheel compounds (company). If
     no: it's a feature.
"""
import copy
import os
import sys
import numpy as np

# allow running from anywhere: put repo root and this dir on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from routing_lab.config import Config
from routing_lab.environment import (
    make_fleet, sample_task, true_success_prob, context as id_context,
)
from routing_lab.routers import AmalgamEngine, OrchestratorMemory, advertised


# --------------------- traced harness (per-task history) -------------------- #
def run_traced(cfg, router, fleet, tasks, rng):
    rc = getattr(router, "route_cost", 0.0)
    hist_cost, hist_solved = [], []
    for t in tasks:
        order = router.rank(t)
        tcost = 0.0; solved = False
        for k, idx in enumerate(order[:cfg.max_attempts]):
            a = fleet[idx]; tcost += rc
            ok = rng.random() < true_success_prob(cfg, a, t)
            tcost += a.cost
            router.observe(t, idx, ok, a.cost, k)
            if ok: solved = True; break
        router.end_task(tcost)
        hist_cost.append(tcost); hist_solved.append(1.0 if solved else 0.0)
    return np.array(hist_cost), np.array(hist_solved)


def windowed_cps(cost, solved, w=250):
    """sliding-window cost-per-success over task index."""
    cc = np.convolve(cost, np.ones(w), "valid")
    ss = np.convolve(solved, np.ones(w), "valid")
    return cc / np.maximum(ss, 1e-9)


# --------------------- warm-started identity engine ------------------------- #
class WarmEngine(AmalgamEngine):
    """Identity engine seeded with the orchestrator's advertised-spec priors, so it
    starts near zero-shot quality and improves from there (the hybrid architecture)."""
    name = "engine-warm"
    def __init__(self, cfg, fleet, adv, prior_w=6.0, budget=None):
        super().__init__(cfg, fleet, budget=budget)
        for i in range(len(fleet)):
            for d in range(cfg.domains):
                x = id_context(cfg, {"domain": d, "difficulty": 0.5, "diff_est": 0.5})
                p = 1.0 / (1.0 + np.exp(-cfg.env.success_slope * (adv[i][d] - 0.5)))
                self.A[i] += prior_w * np.outer(x, x)
                self.b[i] += prior_w * p * x


# --------------------- feature-based (transferable) engine ------------------ #
class FeatureEngine:
    """Learns success ~ shared_linear(features(agent_specs, task)) ACROSS fleets.
    Keyed on features, not agent identity -> knowledge transfers to new fleets."""
    name = "feature-engine"
    route_cost = 0.0; route_lat = 0.0

    def __init__(self, cfg, fleet, adv, alpha=0.5, reg=1.0, eta=0.08, budget=0.55):
        self.cfg = cfg; self.fleet = fleet; self.adv = adv
        self.alpha = alpha; self.eta = eta; self.budget = budget; self.lam = 1.0
        self.d = 6
        self.A = np.eye(self.d) * reg
        self.b = np.zeros(self.d)

    def feat(self, i, task):
        d = task["domain"]; diff = task["diff_est"]
        ac = float(self.adv[i][d])
        return np.array([1.0, ac, self.fleet[i].cost, self.fleet[i].latency,
                         diff, ac * diff])

    def _ucb(self, x, Ainv):
        mean = float(np.clip(x @ (Ainv @ self.b), 0.0, 1.0))
        bonus = self.alpha * float(np.sqrt(max(x @ Ainv @ x, 0.0)))
        return mean + bonus

    def rank(self, task):
        Ainv = np.linalg.inv(self.A)
        s = [self._ucb(self.feat(i, task), Ainv) - self.lam * self.fleet[i].cost
             for i in range(len(self.fleet))]
        return list(np.argsort(s)[::-1])

    def observe(self, task, agent_idx, success, cost, attempt_no):
        x = self.feat(agent_idx, task)
        self.A += np.outer(x, x); self.b += float(success) * x

    def end_task(self, task_cost):
        self.lam = max(0.0, self.lam + self.eta * (task_cost - self.budget))

    def export(self):
        return self.A.copy(), self.b.copy()

    def warm_from(self, A, b):
        self.A = A.copy(); self.b = b.copy()


# ----------------------------- experiments ---------------------------------- #
def make_deploy(cfg, seed):
    fleet = make_fleet(cfg, np.random.default_rng(1000 + seed))
    adv = advertised(cfg, fleet, np.random.default_rng(900 + seed))
    tasks = [sample_task(cfg, np.random.default_rng(seed)) for _ in range(cfg.horizon)]
    return fleet, adv, tasks


def q1_q2_coldstart(cfg, seeds):
    """windowed cost-per-success curves vs task index, averaged over seeds."""
    curves = {"orch+memory": [], "engine-cold": [], "engine-warm": [], "feature-cold": []}
    for s in seeds:
        fleet, adv, tasks = make_deploy(cfg, s)
        def fresh_rng(): return np.random.default_rng(7777 + s)
        rt = {
            "orch+memory": OrchestratorMemory(cfg, fleet, adv, np.random.default_rng(300 + s)),
            "engine-cold": AmalgamEngine(cfg, fleet),
            "engine-warm": WarmEngine(cfg, fleet, adv),
            "feature-cold": FeatureEngine(cfg, fleet, adv, budget=cfg.params.budget),
        }
        for k, r in rt.items():
            c, sv = run_traced(cfg, r, fleet, tasks, fresh_rng())
            curves[k].append(windowed_cps(c, sv))
    return {k: np.mean(v, axis=0) for k, v in curves.items()}


def crossover(curve_engine, curve_orch):
    """first task index where engine becomes <= orchestrator and stays within 3%."""
    n = min(len(curve_engine), len(curve_orch))
    for i in range(n):
        if curve_engine[i] <= curve_orch[i] * 1.03:
            return i
    return None


def q3_transfer(cfg, train_seeds, test_seeds, early=400):
    """Train feature-engine across train fleets; measure held-out early-window
    cost-per-success WITH vs WITHOUT transfer, vs orchestrator."""
    # accumulate a shared feature model across training fleets
    A = b = None
    for s in train_seeds:
        fleet, adv, tasks = make_deploy(cfg, s)
        fe = FeatureEngine(cfg, fleet, adv, budget=cfg.params.budget)
        if A is not None:
            fe.warm_from(A, b)
        run_traced(cfg, fe, fleet, tasks, np.random.default_rng(7777 + s))
        A, b = fe.export()

    res = {"transfer": [], "cold": [], "orch": []}
    for s in test_seeds:
        fleet, adv, tasks = make_deploy(cfg, s)
        # transferred feature engine
        ft = FeatureEngine(cfg, fleet, adv, budget=cfg.params.budget)
    if A is not None:
        ft.warm_from(A, b)
        c, sv = run_traced(cfg, ft, fleet, tasks, np.random.default_rng(7777 + s))
        res["transfer"].append(c[:early].sum() / max(sv[:early].sum(), 1e-9))
        # cold feature engine
        fc = FeatureEngine(cfg, fleet, adv, budget=cfg.params.budget)
        c, sv = run_traced(cfg, fc, fleet, tasks, np.random.default_rng(7777 + s))
        res["cold"].append(c[:early].sum() / max(sv[:early].sum(), 1e-9))
        # orchestrator
        oc = OrchestratorMemory(cfg, fleet, adv, np.random.default_rng(300 + s))
        c, sv = run_traced(cfg, oc, fleet, tasks, np.random.default_rng(7777 + s))
        res["orch"].append(c[:early].sum() / max(sv[:early].sum(), 1e-9))
    return {k: float(np.mean(v)) for k, v in res.items()}, early


def main():
    cfg = Config()
    cfg.horizon = 3000
    cfg.fleet.type = "scalable"; cfg.fleet.n_agents = 24
    cfg.params.budget = 0.30          # reliability-matched to the orchestrator (~95-97%)

    print("==== Q1/Q2  COLD-START & WARM-START (24-agent fleet) ====")
    curves = q1_q2_coldstart(cfg, seeds=list(range(6)))
    orch = curves["orch+memory"]
    for k in ["engine-cold", "engine-warm", "feature-cold"]:
        x = crossover(curves[k], orch)
        # window offset: index i corresponds to task ~ i + window
        t7 = (x + 250) if x is not None else None
        msg = f"~task {t7}" if t7 is not None else "never within horizon"
        print(f"  {k:<13} catches orchestrator at: {msg}")
    print(f"  (steady-state windowed cost/success @ end: "
          f"orch {orch[-1]:.3f} | warm {curves['engine-warm'][-1]:.3f} | "
          f"feat {curves['feature-cold'][-1]:.3f})")

    print("\n==== Q3  CROSS-FLEET TRANSFER  (the moat test) ====")
    for n_train in [0, 2, 8]:
        tr_seeds = list(range(100, 100 + n_train))
        out, early = q3_transfer(cfg, tr_seeds, test_seeds=list(range(6)))
        if n_train == 0:
            print(f"  baseline (no training): cold ${out['cold']:.3f}  "
                  f"orch ${out['orch']:.3f}  (first {early} tasks)")
        else:
            speed = (out["cold"] - out["transfer"]) / out["cold"]
            vs_o = (out["orch"] - out["transfer"]) / out["orch"]
            print(f"  trained on {n_train:>2} fleets -> held-out first {early} tasks: "
                  f"transfer ${out['transfer']:.3f} vs cold ${out['cold']:.3f} "
                  f"({speed:+.0%}) | vs orch ${out['orch']:.3f} ({vs_o:+.0%})")

    # chart
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    xs = np.arange(len(orch)) + 250
    for k, c in [("orch+memory", "#e8710a"), ("engine-cold", "#999999"),
                 ("engine-warm", "#1a73e8"), ("feature-cold", "#34a853")]:
        ax[0].plot(xs[:len(curves[k])], curves[k], color=c, label=k)
    ax[0].set_xlabel("task # (deployment age)")
    ax[0].set_ylabel("windowed cost per success ($)")
    ax[0].set_title("Cold-start: who's worse than the incumbent, for how long")
    ax[0].legend(fontsize=8); ax[0].set_ylim(bottom=0)

    ntr = [0, 1, 2, 4, 8, 12]
    tr_curve, cold_ref, orch_ref = [], None, None
    for n in ntr:
        out, early = q3_transfer(cfg, list(range(100, 100 + n)), list(range(6)))
        tr_curve.append(out["transfer"]); cold_ref = out["cold"]; orch_ref = out["orch"]
    ax[1].plot(ntr, tr_curve, "-o", color="#1a73e8", label="transferred engine")
    ax[1].axhline(cold_ref, ls="--", color="#34a853", label="cold engine (no transfer)")
    ax[1].axhline(orch_ref, ls="--", color="#e8710a", label="orchestrator")
    ax[1].set_xlabel("# prior fleets the engine has seen")
    ax[1].set_ylabel(f"held-out first-{early} cost per success ($)")
    ax[1].set_title("Flywheel: does prior-customer data speed new onboarding?")
    ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig("/home/claude/company_test.png", dpi=130)
    print("\nsaved chart -> /home/claude/company_test.png")


if __name__ == "__main__":
    main()
