"""Reporting: console tables, CSV export, and matplotlib charts for each result type."""
from __future__ import annotations
import csv
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _fmt_pct(x):
    return "n/a" if x is None else f"{x:+.0%}"


def print_report(res):
    t = res["type"]
    if t == "compare":
        print(f"\n{'router':<18}{'success':>9}{'cost/succ':>11}{'tot_cost':>11}{'latency':>9}")
        print("-" * 58)
        for name, r in res["rows"].items():
            print(f"{name:<18}{r['success_rate']:>8.1%}{r['cost_per_success']:>11.3f}"
                  f"{r['total_cost']:>11.1f}{r['mean_latency']:>9.2f}")
    elif t == "frontier":
        print(f"\nfrontier: {res['engine']} (engine) vs {res['baseline']} (baseline)")
        print(f"  engine ceiling   {res['engine_ceiling']:.1%}")
        print(f"  baseline ceiling {res['baseline_ceiling']:.1%}")
        for tgt, d in res["iso"].items():
            print(f"  @ {tgt:.0%} reliability -> engine edge {_fmt_pct(d['edge'])}"
                  + ("" if d["target"] else "   (out of overlap)"))
    else:  # sweeps
        print(f"\n{t}: {res['engine']} vs {res['baseline']}")
        print(f"  {res['xlabel']:<26}{'edge':>8}{'ceil_gap(pts)':>15}")
        for p in res["points"]:
            gap = f"{p['ceiling_gap']*100:+.1f}"
            print(f"  {str(p['x']):<26}{_fmt_pct(p['edge']):>8}{gap:>15}")


def save_csv(res, path):
    t = res["type"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        if t == "compare":
            w.writerow(["router", "success_rate", "cost_per_success", "total_cost", "mean_latency"])
            for name, r in res["rows"].items():
                w.writerow([name, r["success_rate"], r["cost_per_success"],
                            r["total_cost"], r["mean_latency"]])
        elif t == "frontier":
            w.writerow(["which", "success_rate", "cost_per_success"])
            for s, c in res["engine_frontier"]:
                w.writerow([res["engine"], s, c])
            for s, c in res["baseline_frontier"]:
                w.writerow([res["baseline"], s, c])
        else:
            w.writerow([res["xlabel"], "edge", "ceiling_gap_pts", "iso_target"])
            for p in res["points"]:
                w.writerow([p["x"], p["edge"], p["ceiling_gap"], p["iso_target"]])


def save_chart(res, path):
    t = res["type"]
    if t == "compare":
        names = list(res["rows"].keys())
        cps = [res["rows"][n]["cost_per_success"] for n in names]
        plt.figure(figsize=(10, 5))
        plt.bar(names, cps, color="#1a73e8")
        plt.ylabel("cost per successful task ($)")
        plt.title("Router comparison")
        plt.xticks(rotation=30, ha="right")
        for i, v in enumerate(cps):
            plt.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    elif t == "frontier":
        plt.figure(figsize=(7, 5))
        for pts, c, lab in [(res["baseline_frontier"], "#e8710a", res["baseline"]),
                            (res["engine_frontier"], "#1a73e8", res["engine"])]:
            xs = [p[0] for p in sorted(pts)]; ys = [p[1] for p in sorted(pts)]
            plt.plot(xs, ys, "-o", color=c, label=lab)
        plt.xlabel("success rate (reliability)")
        plt.ylabel("cost per successful task ($)")
        plt.title("Cost-reliability frontier (lower-right = better)")
        plt.legend()
    else:
        pts = res["points"]
        xs = [p["x"] for p in pts]
        edges = [(p["edge"] or 0) * 100 for p in pts]
        gaps = [p["ceiling_gap"] * 100 for p in pts]
        fig, ax1 = plt.subplots(figsize=(7, 5))
        ax1.axhline(0, color="#999", lw=0.8)
        ax1.plot(xs, edges, "-o", color="#1a73e8", label="cost edge @ iso-reliability (%)")
        ax1.set_xlabel(res["xlabel"]); ax1.set_ylabel("engine cost edge (%)")
        ax2 = ax1.twinx()
        ax2.plot(xs, gaps, "--s", color="#34a853", label="reliability-ceiling gap (pts)")
        ax2.set_ylabel("ceiling gap (pts)")
        lines = ax1.get_lines()[1:] + ax2.get_lines()
        ax1.legend(lines, [l.get_label() for l in lines], fontsize=8, loc="best")
        plt.title(f"{res['type']}: {res['engine']} vs {res['baseline']}")
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()
