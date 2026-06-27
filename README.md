# agent-routing-lab

A simulation study and configurable test harness for **multi-agent routing** — the
problem of deciding which agent or model should handle a task, under cost, latency,
and reliability constraints, on a heterogeneous fleet.

The repo answers one question with experiments rather than opinion: **is there a
defensible edge in building a learned routing engine versus the "good enough" baseline
of letting an LLM orchestrator route from agent capability descriptions?** The harness
is reusable; the findings are honest, including the parts that argue *against* the idea.

---

## TL;DR of the findings

1. **A learned routing engine beats a cost-aware LLM orchestrator — but the edge is
   modest and conditional.** At matched reliability it runs on the order of ~10–20%
   cheaper per success and reaches a reliability ceiling (~1–2 points) the
   description-based orchestrator structurally can't reach. The exact percentage
   wobbles with settings; the qualitative shape is stable.

2. **The edge grows with fleet scale and with non-stationarity.** More agents are
   harder to characterize from specs, and when the model lineup churns, stale specs
   hurt the orchestrator while a forgetting-enabled engine re-adapts. Best regime:
   large (24+ agent), fast-changing, reliability-critical fleets.

3. **Cold-start is a non-issue.** On a large fleet the engine beats the incumbent
   within ~30 tasks and is ~15% cheaper over the first 400 — no pilot-survival problem.

4. **The cross-fleet data "flywheel" does not compound (key negative result).** Training
   a transferable engine on 1, 2, 4, 8, or 12 prior fleets yields a one-time ~7% head
   start on a new fleet that then **flatlines** — the 12th customer's data helps a new
   customer no more than the 1st's. The "each customer makes us sharper for the next"
   moat is not supported by the simulation.

5. **Net read.** The engine is a real, fast-onboarding product with a *modest* edge and
   a moat based on execution / integration / being first — not a compounding data
   network effect. Whether that is enough depends on questions a simulator cannot
   answer (do rich cross-customer regularities exist; is anyone's pain acute enough to
   pay), which require real multi-customer data.

> ⚠️ **Scope.** These are simulation results under explicit modeling assumptions
> (see `FINDINGS.md`). They characterize the *structure* of the problem and bound the
> edge; they are not a substitute for production data. Read the sweeps as "where is the
> edge large," not "tune until the number looks big."

---

## What's inside

| layer | default | notes |
|---|---|---|
| baselines | always-cheapest / -frontier / random / static-threshold | sanity floor |
| LLM orchestrator | routes on advertised specs, cost-aware, **no learning** | the real rival |
| orchestrator + memory | orchestrator **+ outcome feedback** | what a good team ships |
| amalgam engine | LinUCB success model + cost dual + cascade fallback | the engine |
| engine + forget | amalgam + exponential forgetting | for non-stationary fleets |
| feature engine | shared model over agent *features* (transferable) | for the moat test |
| oracle | knows true success probs | reference bound |

Ideas amalgamated from the literature (all public): bandit-as-routing, cost-controlled
routing, difficulty-aware tiering, and cascade/escalation. The point of the study is
precisely that the *architecture* is replicable — so the interesting question is where,
if anywhere, a durable edge actually lives.

---

## Quickstart

```bash
pip install -r requirements.txt

# head-to-head comparison on a 24-agent fleet
python run.py --experiment compare

# cost-reliability frontier (iso-reliability comparison + ceilings)
python run.py --experiment frontier

# how the edge moves across regimes
python run.py --experiment scale_sweep --scale-grid 6,12,24,48
python run.py --experiment drift_sweep --engine engine+forget --drift-grid 0,0.06,0.12,0.2
python run.py --experiment noise_sweep

# full control via a JSON config
python run.py --config configs/example.json

# the company-viability analysis (cold-start + cross-fleet transfer)
python analysis/company_test_v2.py
```

Every run writes a CSV, a PNG chart, and a snapshot of the exact config used, into
`results/`. Same config + same seeds ⇒ identical numbers.

---

## Repo layout

```
routing_lab/        the package
  config.py         all tunables (commented dataclasses) + JSON load/merge
  environment.py    agents, fleets, task stream, success model, episode runner
  routers.py        every router + a REGISTRY (add your own here)
  metrics.py        frontier / iso-reliability / ceiling helpers
  experiments.py    compare | frontier | scale_sweep | drift_sweep | noise_sweep
  report.py         console tables, CSV, charts
run.py              CLI entry point
analysis/           the transient-dynamics study (cold-start, warm-start, flywheel)
configs/            example JSON config
docs/               result charts referenced in FINDINGS.md
```

## Configuration

Everything lives in `routing_lab/config.py` (commented) or a JSON file. Key knobs:
fleet type/size, description noise, per-route tax, drift cadence/severity, every router
hyperparameter, and the sweep grids. See the config reference at the bottom of
`FINDINGS.md`.

## Extending

Add a router: subclass `Router` in `routing_lab/routers.py`, implement `rank()` (and
optionally `observe()` / `end_task()`), and register it in `REGISTRY`. It's immediately
available to every experiment and to `--engine` / `--baseline`.

## Detailed results

See **[FINDINGS.md](FINDINGS.md)** for the experiment-by-experiment numbers, the charts,
and the modeling assumptions behind each claim.

## License

MIT — see [LICENSE](LICENSE).
