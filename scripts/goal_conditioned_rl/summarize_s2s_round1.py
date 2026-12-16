"""Sim2sim round 1 summary (plan: notes/scratch/experiments/2026-12-09_06-51_crl-sim2sim-id-ood-noisy-scaling-plan.md):
pretraining train / test curves per setting, the pretraining final eval (best vs final checkpoint), the warm-buffer
sanity check and the specialists. Works on partial results (whatever has finished or is running).

Figures (<root>/plots/):
  pretrain_<setting>.png  one panel per arm; hit10 vs pretraining steps, mean over seeds +- std err:
                          train curve (16 fixed training-distribution envs) and the setting's test curve
                          (s1_id / s1_ood: clean sim, s2: noisy sim); the val_id curve (checkpoint selection) dotted
  specialists.png         one panel per setting; each target's specialist curve (hit10 on its own env, all goals)

    .venv-jax/bin/python -m scripts.goal_conditioned_rl.summarize_s2s_round1 [--root runs/crl/s2s]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ARMS = ("baseline", "ctx_critic", "ctx_actor_critic", "oracle_actor_critic")
ARM_NAME = {"baseline": "baseline (no context)", "ctx_critic": "h → critic", "ctx_actor_critic": "h → actor + critic",
            "oracle_actor_critic": "oracle → actor + critic"}
SETTINGS = {"s1_id": "S1-ID (clean, held-out ID targets)", "s1_ood": "S1-OOD (clean, OOD targets)",
            "s2": "S2 (noisy sim, ID targets)"}
# validated categorical palette (dataviz skill, light mode), fixed slot order
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TEXT2, GRID = "#6b6b6b", "#e6e6e6"


def read_log(p: Path):
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def ms(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    if len(x) == 0:
        return "-"
    se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0
    return f"{100 * x.mean():.1f} ± {100 * se:.1f}" + ("" if len(x) > 1 else " (n=1)")


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#9c9c9c")
    ax.tick_params(colors=TEXT2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def curve(runs, key):
    """runs: list of eval-record lists -> (steps, mean, se) over runs on the common steps."""
    series = [{r["steps"]: r[key] for r in ev if key in r} for ev in runs]
    series = [s for s in series if s]
    if not series:
        return None
    steps = sorted(set.union(*[set(s) for s in series]))
    m, se = [], []
    for st in steps:
        v = np.array([s[st] for s in series if st in s])
        m.append(v.mean())
        se.append(v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0)
    return np.array(steps) / 1e6, 100 * np.array(m), 100 * np.array(se)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/crl/s2s")
    a = ap.parse_args()
    root = Path(a.root)
    (root / "plots").mkdir(parents=True, exist_ok=True)
    md = ["# Sim2sim round 1: pretraining, warm buffers, specialists", "",
          "Plan: notes/scratch/experiments/2026-12-09_06-51_crl-sim2sim-id-ood-noisy-scaling-plan.md. hit10 %, mean ± "
          "std err over seeds (n = finished runs).", ""]

    # ------------------------------------------------------------------------------------------ pretraining
    pre = {}
    for arm in ARMS:
        for d in sorted((root / "pretrain").glob(f"{arm}_s[0-9]")):
            log = read_log(d / "train.log")
            pre.setdefault(arm, []).append(dict(dir=d, log=log, ev=[r for r in log if r.get("eval")],
                                                done=any(r.get("all_done") for r in log),
                                                stop=next((r for r in log if r.get("early_stopped")), None),
                                                last=next((r for r in reversed(log) if "steps" in r), {}),
                                                final=json.loads((d / "final_eval.json").read_text())
                                                if (d / "final_eval.json").exists() else None))
    md += ["## Pretraining status", "", "| arm | run | status | steps | best at | best val_id hit10 | hours |",
           "|---|---|---|---|---|---|---|"]
    for arm, rs in pre.items():
        for r in rs:
            best = [x["new_best"] for x in r["log"] if "new_best" in x]
            b = best[-1] if best else {}
            st = "done" if r["done"] else ("early-stopped, final eval" if r["stop"] else "running")
            md.append(f"| {ARM_NAME[arm]} | {r['dir'].name} | {st} | {r['last'].get('steps', 0) / 1e6:.1f}M | "
                      f"{b.get('steps', 0) / 1e6:.1f}M | {100 * b.get('val_hit10', np.nan):.1f} | "
                      f"{r['last'].get('hours', '-')} |")

    groups = ["test_id", "train_envs", "s1_id", "s1_ood", "s2"]
    md += ["", "## Pretraining final eval (2 launches × 35 goals per environment)", "",
           "| arm | checkpoint | " + " | ".join(groups) + " |", "|---|---|" + "---|" * len(groups)]
    for arm, rs in pre.items():
        fin = [r["final"] for r in rs if r["final"]]
        for tag in ("final", "best"):
            cells = [ms([f[tag]["summary"][g]["hit10"] for f in fin if g in f.get(tag, {}).get("summary", {})])
                     for g in groups]
            md.append(f"| {ARM_NAME[arm]} | {tag} | " + " | ".join(cells) + " |")

    for sk, sname in SETTINGS.items():
        fig, axes = plt.subplots(1, len(ARMS), figsize=(16, 3.8), sharey=True)
        for ax, arm in zip(axes, ARMS):
            style(ax)
            ax.set_title(ARM_NAME[arm], fontsize=10, loc="left", color="#1f1f1f")
            evs = [r["ev"] for r in pre.get(arm, [])]
            for key, lab, col, ls in (("train_envs_hit10", "train: training-distribution envs", SERIES[0], "-"),
                                      (f"{sk}_hit10", f"test: {sname}", SERIES[1], "-"),
                                      ("val_id_hit10", "val_id (checkpoint selection)", "#9c9c9c", ":")):
                c = curve(evs, key)
                if c is None:
                    continue
                x, m, se = c
                ax.plot(x, m, ls, color=col, lw=2, label=lab)
                if ls == "-":
                    ax.fill_between(x, m - se, m + se, color=col, alpha=0.15, lw=0)
            ax.set_xlabel("pretraining env steps (M)", fontsize=9, color=TEXT2)
            ax.set_ylim(0, 100)
        axes[0].set_ylabel("hit10 (%)", fontsize=9, color=TEXT2)
        h, l = axes[0].get_legend_handles_labels()
        if not h:
            for ax in axes[1:]:
                h, l = ax.get_legend_handles_labels()
                if h:
                    break
        fig.legend(h, l, frameon=False, fontsize=9, loc="upper center", ncol=3)
        n = {arm: len(pre.get(arm, [])) for arm in ARMS}
        fig.text(0.01, 0.01, f"Pretraining, {sname}. Lines: mean over seeds ({', '.join(f'{ARM_NAME[k]} n={v}' for k, v in n.items())}); "
                 "bands: ± std err. Every point is a fresh deterministic evaluation (35 lattice goals per environment).",
                 fontsize=7.5, color=TEXT2)
        fig.tight_layout(rect=(0, 0.04, 1, 0.9))
        fig.savefig(root / "plots" / f"pretrain_{sk}.png", dpi=130)
        plt.close(fig)

    # ------------------------------------------------------------------------------------------ warm fills
    md += ["", "## Warm buffers (1M-step fill from the final checkpoint) and sanity check", "",
           "Sanity check: the final checkpoint re-evaluated at fill time on pretraining's val_id (1 launch) and "
           "test_id (2 launches), same seeds as pretraining's evals; should match pretraining's numbers within noise.",
           "", "| run | fill done | buffer MB | fill val_id | pretraining val_id (last eval) | fill test_id | "
               "pretraining final-eval test_id |", "|---|---|---|---|---|---|---|"]
    for arm, rs in pre.items():
        for r in rs:
            wd = root / "warm" / r["dir"].name
            log = read_log(wd / "adapt.log")
            pe = json.loads((wd / "pretrain_eval.json").read_text()).get("before", {}) \
                if (wd / "pretrain_eval.json").exists() else {}
            sv = next((x for x in log if "replay_saved" in x), {})
            last_val = r["ev"][-1]["val_id_hit10"] if r["ev"] else np.nan
            ft = (r["final"] or {}).get("final", {}).get("summary", {}).get("test_id", {}).get("hit10", np.nan)
            md.append(f"| {r['dir'].name} | {'yes' if any(x.get('all_done') for x in log) else 'no'} | "
                      f"{sv.get('mb', '-')} | {100 * pe.get('val_id', {}).get('hit10', np.nan):.1f} | "
                      f"{100 * last_val:.1f} | {100 * pe.get('test_id', {}).get('hit10', np.nan):.1f} | {100 * ft:.1f} |")

    # ------------------------------------------------------------------------------------------ specialists
    tg = json.loads(Path("configs/crl/sim2sim/targets.json").read_text())
    md += ["", "## Specialists (one per target, its own sim; plateau stop: ≥ 4M, then 4M without a > 1-point gain)",
           "", "| setting | target | status | steps | window start | best val hit10 | final-ckpt test_id hit10 |",
           "|---|---|---|---|---|---|---|"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
    for ax, (sk, sname) in zip(axes, SETTINGS.items()):
        style(ax)
        ax.set_title(sname, fontsize=10, loc="left", color="#1f1f1f")
        for i, t in enumerate(tg["settings"][sk]["targets"]):
            d = root / "specialists" / f"{t}_s0"
            log = read_log(d / "train.log")
            ev = [r for r in log if r.get("eval")]
            if ev:
                ax.plot([r["steps"] / 1e6 for r in ev], [100 * r["val_id_hit10"] for r in ev], "-", color=SERIES[i],
                        lw=2, label=t)
            done = any(r.get("all_done") for r in log)
            stop = next((r for r in log if r.get("early_stopped")), {})
            best = [x["new_best"] for x in log if "new_best" in x]
            last = next((r for r in reversed(log) if "steps" in r), {})
            fe = json.loads((d / "final_eval.json").read_text()) if (d / "final_eval.json").exists() else None
            md.append(f"| {sk} | {t} | {'done' if done else ('stopped' if stop else ('running' if log else 'queued'))} | "
                      f"{last.get('steps', 0) / 1e6:.1f}M | {stop.get('window_start', 0) / 1e6:.1f}M | "
                      f"{100 * best[-1]['val_hit10'] if best else np.nan:.1f} | "
                      f"{100 * (fe or {}).get('final', {}).get('summary', {}).get('test_id', {}).get('hit10', np.nan):.1f} |")
        ax.set_xlabel("env steps (M)", fontsize=9, color=TEXT2)
        ax.set_ylim(0, 100)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=8, loc="lower right")
    axes[0].set_ylabel("hit10 (%), own environment", fontsize=9, color=TEXT2)
    fig.text(0.01, 0.01, "Specialists: baseline CRL trained from scratch in one target environment; curve = fresh "
             "deterministic evaluation on that environment, all 35 lattice goals.", fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(root / "plots" / "specialists.png", dpi=130)
    plt.close(fig)

    md += ["", "Figures: " + ", ".join(f"`plots/pretrain_{k}.png`" for k in SETTINGS) + ", `plots/specialists.png`."]
    (root / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
