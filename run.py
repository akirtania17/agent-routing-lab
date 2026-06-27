#!/usr/bin/env python3
"""
Run an experiment.

Quick start:
    python run.py                                  # default: 'compare' experiment
    python run.py --experiment frontier
    python run.py --experiment scale_sweep
    python run.py --experiment drift_sweep --drift-grid 0,0.1,0.2
    python run.py --config configs/my_config.json  # full control via a JSON file

Common overrides (anything not overridden uses config defaults):
    --seeds 8 --horizon 4000
    --fleet scalable --n-agents 24
    --description-noise 0.15
    --engine amalgam-engine --baseline orch+memory      # who the sweep compares
    --out results

Everything else (router hyperparams, task distribution, drift cadence, knob grids)
lives in routing_lab/config.py or a JSON config. Same config + same seeds => same
numbers. The sweep experiments report the full regime surface on purpose: read them
as "where is the edge large", not "tune until the number is big".
"""
import argparse
import os
import sys

from routing_lab import config as C
from routing_lab import run_experiment, report


def parse_list(s, cast=float):
    return [cast(x) for x in s.split(",") if x != ""]


def main():
    ap = argparse.ArgumentParser(description="multi-agent routing simulation suite")
    ap.add_argument("--config", help="path to a JSON config (full control)")
    ap.add_argument("--experiment", choices=list(
        ["compare", "frontier", "scale_sweep", "drift_sweep", "noise_sweep"]))
    ap.add_argument("--seeds", type=int)
    ap.add_argument("--horizon", type=int)
    ap.add_argument("--fleet", choices=["scalable", "gapped", "matched", "custom"])
    ap.add_argument("--n-agents", type=int)
    ap.add_argument("--description-noise", type=float)
    ap.add_argument("--engine")
    ap.add_argument("--baseline")
    ap.add_argument("--drift-sigma", type=float, help="enable stationary->drift for compare/frontier")
    ap.add_argument("--scale-grid", type=str)
    ap.add_argument("--drift-grid", type=str)
    ap.add_argument("--noise-grid", type=str)
    ap.add_argument("--out", help="output directory")
    args = ap.parse_args()

    cfg = C.load_json(args.config) if args.config else C.Config()

    if args.experiment: cfg.experiment.type = args.experiment
    if args.seeds: cfg.seeds = args.seeds
    if args.horizon: cfg.horizon = args.horizon
    if args.fleet: cfg.fleet.type = args.fleet
    if args.n_agents: cfg.fleet.n_agents = args.n_agents
    if args.description_noise is not None: cfg.description_noise = args.description_noise
    if args.engine: cfg.experiment.sweep_engine = args.engine
    if args.baseline: cfg.experiment.sweep_baseline = args.baseline
    if args.drift_sigma is not None:
        cfg.env.drift.enabled = args.drift_sigma > 0
        cfg.env.drift.sigma = args.drift_sigma
    if args.scale_grid: cfg.experiment.scale_grid = parse_list(args.scale_grid, int)
    if args.drift_grid: cfg.experiment.drift_grid = parse_list(args.drift_grid, float)
    if args.noise_grid: cfg.experiment.noise_grid = parse_list(args.noise_grid, float)
    if args.out: cfg.output.dir = args.out

    os.makedirs(cfg.output.dir, exist_ok=True)
    print(f"running experiment '{cfg.experiment.type}' | seeds={cfg.seeds} "
          f"horizon={cfg.horizon} fleet={cfg.fleet.type}"
          + (f"(n={cfg.fleet.n_agents})" if cfg.fleet.type == "scalable" else "")
          + f" desc_noise={cfg.description_noise}"
          + (f" drift_sigma={cfg.env.drift.sigma}" if cfg.env.drift.enabled else ""))

    res = run_experiment(cfg)

    if cfg.output.show_table:
        report.print_report(res)
    stem = os.path.join(cfg.output.dir, cfg.experiment.type)
    if cfg.output.csv:
        report.save_csv(res, stem + ".csv")
        print(f"\nsaved {stem}.csv")
    if cfg.output.chart:
        report.save_chart(res, stem + ".png")
        print(f"saved {stem}.png")
    C.dump_json(cfg, stem + "_config.json")
    print(f"saved {stem}_config.json  (exact settings used)")


if __name__ == "__main__":
    main()
