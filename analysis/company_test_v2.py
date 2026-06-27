"""Corrected measurement: cumulative cost-per-success (what a customer actually
experiences over a deployment's first N tasks) + a clean cross-fleet transfer sweep."""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from routing_lab.config import Config
from routing_lab.environment import make_fleet, sample_task
from routing_lab.routers import AmalgamEngine, OrchestratorMemory, advertised
from cold_start_flywheel import (
    run_traced, WarmEngine, FeatureEngine, make_deploy,
)


def cum_cps(cost, solved):
    return np.cumsum(cost) / np.maximum(np.cumsum(solved), 1e-9)


def catch(eng_cum, orch_cum):
    """first task index where engine's cumulative cps drops <= orchestrator's and stays."""
    n = min(len(eng_cum), len(orch_cum))
    for i in range(n):
        if np.all(eng_cum[i:n] <= orch_cum[i:n] * 1.0):
            return i
    return None


def main():
    cfg = Config(); cfg.horizon = 3000
    cfg.fleet.type = "scalable"; cfg.fleet.n_agents = 24
    cfg.params.budget = 0.30
    seeds = list(range(6))

    # ---- cumulative curves (reliability-matched operating point) ----
    keys = ["orch+memory", "engine-cold", "engine-warm", "feature-transfer"]
    acc = {k: [] for k in keys}

    # pre-train a feature model on 8 fleets for the 'feature-transfer' curve
    A = b = None
    for s in range(100, 108):
        fleet, adv, tasks = make_deploy(cfg, s)
        fe = FeatureEngine(cfg, fleet, adv, budget=cfg.params.budget)
        if A is not None: fe.warm_from(A, b)
        run_traced(cfg, fe, fleet, tasks, np.random.default_rng(7777 + s))
        A, b = fe.export()

    for s in seeds:
        fleet, adv, tasks = make_deploy(cfg, s)
        rng = lambda: np.random.default_rng(7777 + s)
        builders = {
            "orch+memory": OrchestratorMemory(cfg, fleet, adv, np.random.default_rng(300 + s)),
            "engine-cold": AmalgamEngine(cfg, fleet, budget=cfg.params.budget),
            "engine-warm": WarmEngine(cfg, fleet, adv, budget=cfg.params.budget),
            "feature-transfer": FeatureEngine(cfg, fleet, adv, budget=cfg.params.budget),
        }
        builders["feature-transfer"].warm_from(A, b)
        for k, r in builders.items():
            c, sv = run_traced(cfg, r, fleet, tasks, rng())
            acc[k].append(cum_cps(c, sv))
    cur = {k: np.mean(v, axis=0) for k, v in acc.items()}

    print("==== COLD-START: cumulative cost/success over a deployment ====")
    print("(reliability matched ~95-97%; lower = better; 'catch' = tasks until engine "
          "beats incumbent for good)")
    orch = cur["orch+memory"]
    for k in ["engine-cold", "engine-warm", "feature-transfer"]:
        ct = catch(cur[k], orch)
        early = cur[k][399]; e_o = orch[399]
        gap = (early - e_o) / e_o
        ct_s = f"task {ct}" if ct is not None else "never within 3000"
        print(f"  {k:<17} catches incumbent at {ct_s:<18} | "
              f"first-400 cum cost/succ {early:.3f} vs orch {e_o:.3f} ({gap:+.0%})")
    print(f"  steady-state (task 3000): " +
          " | ".join(f"{k.split('-')[0]} {cur[k][-1]:.3f}" for k in keys))

    print("\n==== CROSS-FLEET TRANSFER (the moat): held-out first-400 cost/success ====")
    EARLY = 400
    cold_ref = orch_ref = None
    traj = []
    for n_train in [1, 2, 4, 8, 12]:
        Ai = bi = None
        for s in range(200, 200 + n_train):
            fleet, adv, tasks = make_deploy(cfg, s)
            fe = FeatureEngine(cfg, fleet, adv, budget=cfg.params.budget)
            if Ai is not None: fe.warm_from(Ai, bi)
            run_traced(cfg, fe, fleet, tasks, np.random.default_rng(7777 + s))
            Ai, bi = fe.export()
        tr, cold, orc = [], [], []
        for s in seeds:
            fleet, adv, tasks = make_deploy(cfg, s)
            ft = FeatureEngine(cfg, fleet, adv, budget=cfg.params.budget); ft.warm_from(Ai, bi)
            c, sv = run_traced(cfg, ft, fleet, tasks, np.random.default_rng(7777 + s))
            tr.append(c[:EARLY].sum() / max(sv[:EARLY].sum(), 1e-9))
            fc = FeatureEngine(cfg, fleet, adv, budget=cfg.params.budget)
            c, sv = run_traced(cfg, fc, fleet, tasks, np.random.default_rng(7777 + s))
            cold.append(c[:EARLY].sum() / max(sv[:EARLY].sum(), 1e-9))
            oc = OrchestratorMemory(cfg, fleet, adv, np.random.default_rng(300 + s))
            c, sv = run_traced(cfg, oc, fleet, tasks, np.random.default_rng(7777 + s))
            orc.append(c[:EARLY].sum() / max(sv[:EARLY].sum(), 1e-9))
        T, Cd, O = np.mean(tr), np.mean(cold), np.mean(orc)
        cold_ref, orch_ref = Cd, O
        traj.append((n_train, T))
        print(f"  trained on {n_train:>2} prior fleets -> transfer {T:.3f} | "
              f"cold {Cd:.3f} ({(Cd-T)/Cd:+.0%}) | orch {O:.3f} ({(O-T)/O:+.0%})")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    xs = np.arange(len(orch))
    cmap = {"orch+memory": "#e8710a", "engine-cold": "#999999",
            "engine-warm": "#1a73e8", "feature-transfer": "#34a853"}
    for k in keys:
        ax[0].plot(xs[:len(cur[k])], cur[k], color=cmap[k], label=k)
    ax[0].set_xlim(0, 1500); ax[0].set_ylim(bottom=0)
    ax[0].set_xlabel("task # since deployment start")
    ax[0].set_ylabel("cumulative cost per success ($)")
    ax[0].set_title("Cold-start: cost a customer pays over early deployment")
    ax[0].legend(fontsize=8)
    nt = [t[0] for t in traj]; tv = [t[1] for t in traj]
    ax[1].plot(nt, tv, "-o", color="#1a73e8", label="transferred engine (held-out)")
    ax[1].axhline(cold_ref, ls="--", color="#34a853", label="cold engine (no prior data)")
    ax[1].axhline(orch_ref, ls="--", color="#e8710a", label="orchestrator")
    ax[1].set_xlabel("# prior fleets' data accumulated")
    ax[1].set_ylabel("held-out first-400 cost per success ($)")
    ax[1].set_title("The moat test: does prior-customer data help a new customer?")
    ax[1].legend(fontsize=8)
    plt.tight_layout(); plt.savefig("/home/claude/company_test.png", dpi=130)
    print("\nsaved chart -> /home/claude/company_test.png")


if __name__ == "__main__":
    main()
