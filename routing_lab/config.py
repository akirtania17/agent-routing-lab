"""
Central configuration. Edit configs/default.py (a plain dict) for everything, or
override the common knobs from the command line (see run.py --help).

Every tunable lives here so experiments are reproducible: same config + same seeds
== same numbers. Nothing in the suite reads a hidden default elsewhere.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
import copy
import json


# ----------------------------- sub-configs ---------------------------------- #
@dataclass
class FleetCfg:
    type: str = "scalable"          # scalable | gapped | matched | custom
    n_agents: int = 24              # used by 'scalable'
    custom_agents: list = field(default_factory=list)  # for type='custom':
    #   [{"name","cost","latency","competence":[..per domain..]}, ...]


@dataclass
class TaskCfg:
    difficulty_alpha: float = 2.2   # Beta(a,b) shape for task difficulty in [0,1]
    difficulty_beta: float = 2.2
    diff_noise: float = 0.12        # noise on the difficulty ESTIMATE the routers see


@dataclass
class DriftCfg:
    enabled: bool = False
    every: int = 600                # perturb true competence every N tasks
    sigma: float = 0.0              # std of the perturbation (0 = stationary)


@dataclass
class EnvCfg:
    success_slope: float = 6.0      # sharpness of success prob vs (competence-difficulty)
    route_cost: float = 0.003       # $ charged PER routing decision to LLM-based routers
    route_latency: float = 0.30     # s added per routing decision (LLM-based routers)
    drift: DriftCfg = field(default_factory=DriftCfg)


@dataclass
class RouterParams:
    # amalgam / engine
    alpha: float = 0.6              # LinUCB exploration bonus
    reg: float = 1.0                # ridge regularizer
    eta: float = 0.08               # cost-dual step size
    budget: float = 0.55            # target $/task (the cost knob)
    gamma: float = 0.997            # forgetting factor (engine+forget)
    # orchestrator family
    mu: float = 0.55                # cost aversion (the orchestrator cost knob)
    domain_err: float = 0.07        # P(misreads task domain)
    prior_strength: float = 4.0     # orch+memory: weight of advertised prior vs outcomes


@dataclass
class ExperimentCfg:
    type: str = "compare"           # compare | frontier | scale_sweep | drift_sweep | noise_sweep
    # cost-knob grids for frontier / iso-reliability:
    engine_budgets: list = field(default_factory=lambda: [0.08, 0.2, 0.45, 0.9, 1.6])
    orch_mus: list = field(default_factory=lambda: [0.05, 0.15, 0.35, 0.7, 1.2])
    iso_targets: list = field(default_factory=lambda: [0.90, 0.93, 0.95])
    # sweep grids:
    scale_grid: list = field(default_factory=lambda: [6, 12, 24, 48])
    drift_grid: list = field(default_factory=lambda: [0.0, 0.06, 0.12, 0.20])
    noise_grid: list = field(default_factory=lambda: [0.0, 0.06, 0.12, 0.18, 0.25])
    # for sweeps: who is "the engine" and who is "the baseline" to compare:
    sweep_engine: str = "amalgam-engine"
    sweep_baseline: str = "orch+memory"


@dataclass
class OutputCfg:
    dir: str = "results"
    csv: bool = True
    chart: bool = True
    show_table: bool = True


@dataclass
class Config:
    seeds: int = 8
    horizon: int = 4000             # tasks per episode
    domains: int = 3
    max_attempts: int = 3           # 1 try + (max_attempts-1) cascade fallbacks
    description_noise: float = 0.15  # advertised competence = true + N(0, this)
    routers: list = field(default_factory=lambda: [
        "always-cheapest", "static-threshold", "llm-orchestrator",
        "orch+memory", "amalgam-engine", "engine+forget", "oracle",
    ])
    fleet: FleetCfg = field(default_factory=FleetCfg)
    tasks: TaskCfg = field(default_factory=TaskCfg)
    env: EnvCfg = field(default_factory=EnvCfg)
    params: RouterParams = field(default_factory=RouterParams)
    experiment: ExperimentCfg = field(default_factory=ExperimentCfg)
    output: OutputCfg = field(default_factory=OutputCfg)


# ----------------------------- helpers -------------------------------------- #
def from_dict(d: dict) -> Config:
    """Build a Config from a (possibly partial) nested dict, filling defaults."""
    base = Config()
    def merge(obj, patch):
        for k, v in patch.items():
            if not hasattr(obj, k):
                raise KeyError(f"unknown config key: {k}")
            cur = getattr(obj, k)
            if hasattr(cur, "__dataclass_fields__") and isinstance(v, dict):
                merge(cur, v)
            else:
                setattr(obj, k, v)
    merge(base, d)
    return base


def to_dict(cfg: Config) -> dict:
    return asdict(cfg)


def load_json(path: str) -> Config:
    with open(path) as f:
        return from_dict(json.load(f))


def dump_json(cfg: Config, path: str):
    with open(path, "w") as f:
        json.dump(to_dict(cfg), f, indent=2)
