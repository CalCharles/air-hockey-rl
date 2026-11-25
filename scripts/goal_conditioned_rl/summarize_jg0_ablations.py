"""Progress / comparison table for the jg0 50M ablations (runs/crl/jg0_ablations_50M/*/train.log).

Per run: progress, speed, health (skipped updates, minutes since the last log line), the in-training lattice eval
(175 episodes every 2M steps): best hit10 and where, hit10 at 10/20/30/40/50M, the mean of the last 5 evals, and
the trend = least-squares slope of hit10 over the evals from 25M on, in points per 10M steps (> 0: still improving;
~0: plateau; < 0: declining). Then the final 700-episode evals (eval_{best,final}_{own,base}.json) when present.

    .venv/bin/python -m scripts.goal_conditioned_rl.summarize_jg0_ablations [--reference <original train.log>]

--reference adds the original 450M jg0_best_s0 run, cut at 50M, as a row (its train.log lives on lovelace).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "runs/crl/jg0_ablations_50M"
TREND_FROM = 25e6


def load(path, max_steps=None):
    rounds, evals, done = [], [], None
    for line in Path(path).read_text().splitlines():
        try:
            d = json.loads(line)
        except json.JSONDecodeError:
            continue
        if max_steps and d.get("steps", 0) > max_steps:
            continue
        if d.get("eval"):
            evals.append(d)
        elif "done" in d:
            done = d
        elif "round" in d and "t_train" in d:
            rounds.append(d)
    return rounds, evals, done


def at(evals, step):
    """hit10 of the eval closest to ``step`` (within 2M)."""
    if not evals:
        return None
    e = min(evals, key=lambda e: abs(e["steps"] - step))
    return e["hit10"] if abs(e["steps"] - step) <= 2e6 else None


def pct(x):
    return "   -" if x is None else f"{100 * x:4.0f}"


def row(name, path, max_steps=None):
    rounds, evals, done = load(path, max_steps)
    if not rounds:
        return f"{name:22s} (no rounds logged yet)"
    last = rounds[-1]
    pol = [r for r in rounds[1:]] or rounds  # round 1 includes the compile
    s_round = np.median([r["t_collect"] + r["t_train"] for r in pol[-10:]])
    age = (time.time() - Path(path).stat().st_mtime) / 60
    skipped = int(max(r.get("skipped_updates", 0) for r in rounds))
    status = "done" if done else (f"STALL {age:.0f}m" if age > 15 else "running")
    if max_steps:
        status = "ref"
    best = max(evals, key=lambda e: (e["hit10"], -e["min_dist"])) if evals else None
    late = [e for e in evals if e["steps"] >= TREND_FROM]
    slope = None
    if len(late) >= 3:
        x = np.array([e["steps"] for e in late]) / 1e7
        slope = np.polyfit(x, [e["hit10"] for e in late], 1)[0]
    last5 = np.mean([e["hit10"] for e in evals[-5:]]) if evals else None
    return (f"{name:22s} {status:9s} {last['steps'] / 1e6:5.1f}M {s_round:5.0f}s {skipped:4d} | "
            + (f"{pct(best['hit10'])} @{best['steps'] / 1e6:3.0f}M {pct(best['stop'])} {pct(best['dropped'])} | "
               if best else "   -        -    - | ")
            + " ".join(pct(at(evals, s * 1e6)) for s in (10, 20, 30, 40, 50))
            + f" | {pct(last5)}  " + ("    -" if slope is None else f"{100 * slope:+5.1f}")
            + f" | {last.get('critic_loss', float('nan')):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--reference", default=None, help="original run's train.log (cut at 50M)")
    a = ap.parse_args()
    root = Path(a.root)
    print("in-training lattice eval (175 episodes), hit10 = puck within 10 cm of the goal, in %")
    print(f"{'run':22s} {'status':9s} {'steps':>6s} {'s/rnd':>6s} {'skip':>4s} | best  at   stop drop | "
          f"  10M  20M  30M  40M  50M | last5 trend/10M | critic")
    if a.reference:
        print(row("original jg0_best (ref)", a.reference, max_steps=50e6))
    runs = sorted(root.glob("jg0_*_s*/train.log"))
    for p in runs:
        print(row(p.parent.name, p))
    finals = sorted(root.glob("jg0_*_s*/eval_*.json"))
    if finals:
        print("\nfinal lattice eval (700 episodes), mean ± std err in %  [original run: best 22M 65.0 ± 1.8 hit10, "
              "47.7 dropped; final 450M 59.6 / 63.7]")
        print(f"{'run':22s} {'policy':6s} {'env':4s} | {'hit10':>11s} {'hit5':>11s} {'stop':>11s} {'held':>9s} "
              f"{'dropped':>11s} {'survived':>11s}")
        for f in finals:
            d = json.loads(f.read_text())
            _, tag, env = f.stem.split("_")
            fmt = lambda k: f"{100 * d[k][0]:5.1f}±{100 * d[k][1]:4.1f}"
            print(f"{f.parent.name:22s} {tag:6s} {env:4s} | {fmt('hit10')} {fmt('hit5')} {fmt('stop')} "
                  f"{100 * d['held'][0]:9.1f} {fmt('dropped')} {fmt('survived_full')}")


if __name__ == "__main__":
    main()
