"""Plots + summary table for the CRL + DR context-encoder precursor (train_jg0_dr.py runs).

    .venv/bin/python -m scripts.goal_conditioned_rl.summarize_jg0_dr_context --root runs/crl/jg0_dr_context

Reads <root>/<arm>_s<seed>/train.log (+ final_eval.json) and writes <root>/summary.md and <root>/plots/*.png:
    eval_hit10.png      val_id / ood_all hit10 over training (mean +- std over seeds)
    crl_losses.png      critic loss, actor loss, entropy, alpha
    encoder.png         encoder held-out MSE vs shuffled-h MSE, context-row MSE, sigma, KL
    h_drift.png         h drift on fixed probe contexts, probe spread, linear-probe R^2 of the DR parameters
    collect.png         training-lane episode length / drop fraction
    final_ood_axis.png  final (best-checkpoint) hit10 per single-axis OOD set
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ARMS = ["baseline", "ctx_critic", "ctx_actor_critic", "oracle_actor_critic"]
LABEL = dict(baseline="baseline (no h)", ctx_critic="h -> critic", ctx_actor_critic="h -> actor + critic",
             oracle_actor_critic="oracle -> actor + critic")
COLOR = dict(baseline="#257de0", ctx_critic="#f47230", ctx_actor_critic="#00b894", oracle_actor_critic="#f2a600")
STYLE = dict(baseline="-", ctx_critic="--", ctx_actor_critic="-", oracle_actor_critic=":")


def load(root: Path):
    runs = defaultdict(dict)
    for d in sorted(root.glob("*_s*")):
        m = re.match(r"(.+)_s(\d+)$", d.name)
        if not m or not (d / "train.log").exists():
            continue
        recs = [json.loads(l) for l in open(d / "train.log") if l.strip()]
        fe = json.loads((d / "final_eval.json").read_text()) if (d / "final_eval.json").exists() else None
        runs[m.group(1)][int(m.group(2))] = dict(recs=recs, final=fe)
    return runs


def series(recs, key, kind):
    sel = [r for r in recs if (kind == "eval") == bool(r.get("eval")) and "round" in r and key in r]
    return np.array([r["steps"] for r in sel]) / 1e6, np.array([r[key] for r in sel], float)


def band(ax, runs, arm, key, kind, label=True):
    xs, ys = [], []
    for s, r in runs[arm].items():
        x, y = series(r["recs"], key, kind)
        if len(x):
            xs.append(x)
            ys.append(y)
    if not xs:
        return
    n = min(map(len, xs))
    x, Y = xs[0][:n], np.stack([y[:n] for y in ys])
    mu, sd = Y.mean(0), Y.std(0)
    ax.plot(x, mu, STYLE[arm], color=COLOR[arm], lw=2, marker="o" if kind == "eval" else None, ms=4,
            label=f"{LABEL[arm]} (n={len(runs[arm])})" if label else None)
    if len(ys) > 1:
        ax.fill_between(x, mu - sd, mu + sd, color=COLOR[arm], alpha=0.15, lw=0)


def style(ax, title, ylabel):
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_xlabel("env steps (M)", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(alpha=0.25, lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8)


def grid(runs, arms, panels, path, kind_default="train"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(panels)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 3.3 * rows), squeeze=False)
    for i, (key, title, ylabel, kind, only) in enumerate(panels):
        ax = axes[i // cols, i % cols]
        for arm in arms:
            if only and arm not in only:
                continue
            band(ax, runs, arm, key, kind)
        style(ax, title, ylabel)
    for j in range(n, rows * cols):
        axes[j // cols, j % cols].axis("off")
    h, l = [], []
    for ax in axes.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def ms(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return "-"
    return f"{100 * np.mean(vals):.1f} ± {100 * np.std(vals):.1f}" if len(vals) > 1 else f"{100 * vals[0]:.1f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="runs/crl/jg0_dr_context")
    p.add_argument("--specialists", default=None, help="run_specialists root: adds the DR-vs-specialist gap table")
    a = p.parse_args()
    root = Path(a.root)
    runs = load(root)
    arms = [x for x in ARMS if x in runs] + [x for x in runs if x not in ARMS]
    for x in arms:
        COLOR.setdefault(x, "#808080")
        STYLE.setdefault(x, "-.")
        LABEL.setdefault(x, x)
    (root / "plots").mkdir(exist_ok=True)
    enc_arms = [x for x in arms if x.startswith("ctx")]
    grid(runs, arms, [("val_id_hit10", "ID (val_id, 16 sets) hit10", "hit10", "eval", None),
                      ("ood_all_hit10", "OOD (ood_all, 16 sets) hit10", "hit10", "eval", None),
                      ("val_id_dropped", "ID dropped", "fraction", "eval", None),
                      ("val_id_stop", "ID stop at goal", "fraction", "eval", None),
                      ("ood_all_dropped", "OOD dropped", "fraction", "eval", None),
                      ("collect_hit10", "training lanes hit10", "fraction", "train", None)],
         root / "plots" / "eval_hit10.png")
    grid(runs, arms, [("critic_loss", "critic loss (InfoNCE + lse penalty)", "loss", "train", None),
                      ("actor_loss", "actor loss", "loss", "train", None),
                      ("entropy", "policy entropy", "nats", "train", None),
                      ("alpha", "entropy temperature", "alpha", "train", None),
                      ("q", "critic score of actor actions", "score", "train", None),
                      ("logsumexp", "logsumexp", "value", "train", None)],
         root / "plots" / "crl_losses.png")
    if enc_arms:
        grid(runs, arms, [("enc_mse", "encoder held-out MSE (own h)", "MSE", "train", enc_arms),
                          ("enc_mse_shuffled_h", "held-out MSE, h of another instance", "MSE", "train", enc_arms),
                          ("enc_mse_ctx", "MSE on the context's own rows", "MSE", "train", enc_arms),
                          ("enc_sigma", "mean sigma", "sigma", "train", enc_arms),
                          ("enc_kl", "KL(q || N(0, I)) (not in the loss at kl_coef 0)", "nats", "train", enc_arms),
                          ("val_id_enc_mse", "eval: held-out MSE on scored episodes (ID)", "MSE", "eval",
                           enc_arms)],
             root / "plots" / "encoder.png")
        grid(runs, arms, [("h_drift_rel", "h drift per round on fixed probe contexts (relative)", "|dh| / |h|",
                           "train", enc_arms),
                          ("h_probe_spread", "mean distance between probe sets' h", "distance", "train", enc_arms),
                          ("h_probe_r2_mean", "linear-probe R^2: DR params from h (mean over 10)", "R^2", "train",
                           enc_arms),
                          ("h_probe_norm", "|h| on probe contexts", "norm", "train", enc_arms)],
             root / "plots" / "h_drift.png")
    grid(runs, arms, [("ep_len", "training episode length", "steps", "train", None),
                      ("drop_frac", "training episodes ending in a drop", "fraction", "train", None),
                      ("t_train", "train seconds / round", "s", "train", None),
                      ("t_collect", "collect seconds / round", "s", "train", None)],
         root / "plots" / "collect.png")

    # ------------------------------------------------------------------------------------------- table
    lines = [f"# CRL + DR context precursor: {root}", "",
             "hit10 (%) = puck within 10 cm of the lattice goal at some step of the 600-step episode; mean ± std over "
             "seeds. Final eval: test_id 64 sets, ood_all 64, ood_axis 19, nominal 1; x 35 goals x launches.", ""]
    groups = ["test_id", "ood_all", "ood_axis", "nominal"]
    if any(r["final"] and "targets" in r["final"].get("best", {}).get("summary", {}) for a_ in arms
           for r in runs[a_].values()):
        groups.append("targets")
    for tag in ("best", "final"):
        lines += [f"## {tag} checkpoint" + (" (selected on val_id hit10)" if tag == "best" else ""), "",
                  "| arm | seeds | " + " | ".join(f"{g} hit10" for g in groups) + " | test_id dropped | ood_all dropped "
                  "| test_id stop |", "|---" * (len(groups) + 5) + "|"]
        for arm in arms:
            fins = [r["final"][tag]["summary"] for r in runs[arm].values() if r["final"] and tag in r["final"]]
            if not fins:
                lines.append(f"| {arm} | 0 (running) |" + " |" * (len(groups) + 3))
                continue
            cells = [ms([f[g]["hit10"] for f in fins if g in f]) for g in groups]
            lines.append(f"| {arm} | {len(fins)} | " + " | ".join(cells) + f" | {ms([f['test_id']['dropped'] for f in fins])}"
                         f" | {ms([f['ood_all']['dropped'] for f in fins])} | {ms([f['test_id']['stop'] for f in fins])} |")
        lines.append("")
    # progress
    lines += ["## progress", "", "| arm | seed | steps (M) | hours | last val_id hit10 | last ood_all hit10 | best |",
              "|---|---|---|---|---|---|---|"]
    for arm in arms:
        for s, r in sorted(runs[arm].items()):
            tr = [x for x in r["recs"] if "round" in x and not x.get("eval")]
            ev = [x for x in r["recs"] if x.get("eval")]
            bst = [x["new_best"] for x in r["recs"] if "new_best" in x]
            lines.append(f"| {arm} | {s} | {tr[-1]['steps'] / 1e6 if tr else 0:.1f} | {tr[-1]['hours'] if tr else 0} | "
                         f"{ev[-1]['val_id_hit10']:.3f} | {ev[-1]['ood_all_hit10']:.3f} | "
                         f"{bst[-1]['val_hit10']:.3f} @ {bst[-1]['steps'] / 1e6:.0f}M |" if ev else
                         f"| {arm} | {s} | {tr[-1]['steps'] / 1e6 if tr else 0:.1f} | - | - | - | - |")
    # DR arms vs specialists on the specialists' own environments
    if a.specialists:
        spec = {}
        for d in sorted(Path(a.specialists).glob("*_s*")):
            fe = d / "final_eval.json"
            if fe.exists():
                F = json.loads(fe.read_text())
                spec[re.sub(r"_s\d+$", "", d.name)] = max(F[t_]["summary"]["nominal"]["hit10"] for t_ in ("best", "final")
                                                         if t_ in F)
        names = None
        table = {}
        for arm in arms:
            for r in runs[arm].values():
                if not r["final"] or "best" not in r["final"] or not r["final"].get("target_names"):
                    continue
                names = r["final"]["target_names"]
                table.setdefault(arm, []).append(r["final"]["best"]["detail"]["targets"]["hit10_per_set"])
        if names:
            lines += ["", "## gap: DR arms (best checkpoint) vs a specialist trained directly on each environment", "",
                      "| environment | specialist (own env) | " + " | ".join(arms) + " |", "|---" * (len(arms) + 2) + "|"]
            for i, nm in enumerate(names):
                cells = [ms([v[i] for v in table[arm_]]) if arm_ in table else "-" for arm_ in arms]
                sp = f"{100 * spec[nm]:.1f}" if nm in spec else "-"
                lines.append(f"| {nm} | {sp} | " + " | ".join(cells) + " |")
    # ood axis plot
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = None
        fig, ax = plt.subplots(figsize=(12, 3.8))
        w = 0.8 / max(1, len(arms))
        for i, arm in enumerate(arms):
            vals = [r["final"]["best"]["detail"]["ood_axis"]["hit10_per_set"] for r in runs[arm].values()
                    if r["final"] and "best" in r["final"]]
            if not vals:
                continue
            names = next(r["final"]["ood_axis_names"] for r in runs[arm].values() if r["final"])
            v = np.mean(vals, 0)
            ax.bar(np.arange(len(v)) + (i - (len(arms) - 1) / 2) * w, v, w * 0.92, color=COLOR[arm],
                   label=LABEL[arm])
        if names:
            ax.set_xticks(np.arange(len(names)))
            ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
            style(ax, "single-parameter OOD (+-40 %), best checkpoint, mean over seeds", "hit10")
            ax.set_xlabel("")
            ax.legend(fontsize=8, frameon=False, ncol=len(arms))
            fig.tight_layout()
            fig.savefig(root / "plots" / "final_ood_axis.png", dpi=130)
        plt.close(fig)
    except Exception as e:  # noqa: BLE001
        lines.append(f"\n(ood_axis plot failed: {e})")
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
