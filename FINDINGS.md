# Findings

Experiment-by-experiment results from `agent-routing-lab`. All numbers are means over
multiple seeds at the stated settings. Because these come from a simulator, exact
percentages move with knob grids and seed counts — the **qualitative shape** is what's
stable and what should be trusted.

---

## 1. Head-to-head comparison

24-agent heterogeneous fleet, 6 seeds × 3000 tasks.

| router | success | cost/success |
|---|---|---|
| always-cheapest | 79.5% | $0.176 (but low reliability) |
| static-threshold | 91.9% | $1.190 (specialist-blind) |
| llm-orchestrator | 97.2% | $0.217 |
| orch+memory | 97.1% | $0.240 |
| amalgam-engine | 98.7% | $0.322 |
| oracle | 99.3% | $0.183 |

![compare](docs/01_compare.png)

Cost-per-success flatters low-reliability strategies (always-cheapest looks "cheap" but
solves only ~80%), which is why all later comparisons are done **at matched
reliability**.

## 2. Cost-reliability frontier (iso-reliability)

Sweeping each side's cost knob and comparing at equal reliability: the engine is
~15% cheaper per success across the 90–95% band and reaches a **98.8% ceiling** the
orchestrator can't (it tops out at ~97.2%).

![frontier](docs/02_frontier.png)

## 3. Scale sweep — the structural finding

Engine edge vs `orch+memory` at matched reliability grows with fleet size:

| agents | edge | ceiling gap |
|---|---|---|
| 6 | +10% | ~0 pts |
| 12 | +12% | +1.3 pts |
| 24 | +16% | +1.3 pts |
| 48 | +20% | +0.8 pts |

![scale](docs/03_scale_sweep.png)

More agents → harder to characterize from specs → more for the learner to exploit.
**ICP signal: large fleets.**

## 4. Drift sweep — non-stationarity and a key operational caveat

`engine+forget` vs `orch+memory`, 24-agent fleet, true performance perturbed
periodically while advertised specs stay stale:

| drift σ | edge |
|---|---|
| 0.00 | **−33%** (forgetting hurts when there's nothing to forget) |
| 0.06 | +20% |
| 0.12 | +16% |
| 0.20 | +18% |

![drift](docs/04_drift_sweep.png)

**Operational lesson:** ship plain `amalgam-engine` on stable fleets and `engine+forget`
*only* when the lineup actually churns. Forgetting by default burns money on stationary
customers.

## 5. Noise sweep — where the edge does *not* come from

Edge vs description noise is roughly flat (~16–19%). Large competence gaps keep the
orchestrator robust to noisy specs, so the engine's advantage comes from exploration
finding better agents + the cost dual — **not** from correcting wrong descriptions. The
"descriptions lie" story is not the source of the edge.

## 6. Company-viability: transient dynamics

24-agent fleet, reliability-matched operating point (~95–97%).

**Cold-start.** Cumulative cost-per-success over a deployment's first tasks:

- plain engine catches the incumbent by **~task 30**, and is **−15%** (cheaper) over the
  first 400 tasks. No pilot-survival problem.
- naive warm-start (seeding spec priors) actually *hurt* here and is omitted as a fix —
  cold-start wasn't the problem it was meant to solve.

**Cross-fleet transfer (the moat test).** Train a transferable feature-engine on N prior
fleets, then measure a held-out fleet's first-400 cost/success:

| prior fleets | transfer | vs cold engine | vs orchestrator |
|---|---|---|---|
| 1 | $0.274 | +7% | +0% |
| 2 | $0.273 | +7% | +1% |
| 4 | $0.274 | +7% | +0% |
| 8 | $0.272 | +8% | +1% |
| 12 | $0.272 | +7% | +1% |

![company](docs/05_company_test.png)

The transfer benefit appears entirely from the **first** prior fleet and then
**flatlines** — no compounding. The transferred engine merely ties the orchestrator on a
fresh fleet, and is beaten by the simple identity engine run cold. **The compounding
data-moat thesis is not supported in simulation.**

---

## Modeling assumptions (read before over-reading any number)

- **Fleets** are generated from simple families (gapped / matched / scalable). Real
  fleets are more heterogeneous, which would likely *weaken* cross-fleet transfer
  further — but could also contain rich cross-customer regularities (provider-level
  failure modes, task-taxonomy priors) that this 6-feature linear model cannot capture
  and therefore cannot transfer. The transfer result is a property of *this*
  representation, not a proof that none can compound.
- **Success model** is `sigmoid(slope · (competence − difficulty))` per domain; agents
  have hidden true competence, routers see only noisy *advertised* competence.
- **Per-route tax**: LLM-based routers pay a configurable cost + latency per routing
  decision (an LLM call on the critical path); the engine's routing is treated as ~free
  (a matrix op).
- **Iso-reliability** comparisons interpolate cost at matched success rate, because
  cost-per-success at different reliabilities is not comparable.
- All randomness derives from `seeds`; results are reproducible.

## Config reference (abridged)

- `seeds`, `horizon`, `domains`, `max_attempts`
- `description_noise` — advertised vs true competence gap
- `fleet.type` — `scalable` (`n_agents`) | `gapped` | `matched` | `custom`
- `tasks` — difficulty distribution + estimate noise
- `env.route_cost` / `env.route_latency` — per-route tax
- `env.drift` — `{enabled, every, sigma}` for non-stationarity
- `params` — `alpha, reg, eta, budget, gamma, mu, domain_err, prior_strength`
- `experiment` — type, `engine_budgets`, `orch_mus`, `iso_targets`, sweep grids,
  `sweep_engine`, `sweep_baseline`
