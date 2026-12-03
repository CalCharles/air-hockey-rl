"""Buffer sanity check of the 11.2 warm-replay redo (run_adapt_11_2_warm2.sh, stage 1): is the frozen-policy warm
buffer a faithful stand-in for the replay pretraining had at its best checkpoint?

Per run (from <root>/<arm>_s<seed>/pretrain_eval.json + the pretraining run dir):
  1. pipeline: the checkpoint re-evaluated with pretraining's eval vs pretraining's own numbers (val_id at the best
     step from train.log, test_id from final_eval.json "best"). Same policy, so only numerics may differ.
  2. buffer contents: fill collection stats vs pretraining's collection stats in the rounds whose data the 1M
     replay held at the best step (best round - 2 .. best round).
  3. buffer in use: 20k source-sim transitions / 2000 updates on the warm buffer (append_dr), val_id per chunk and
     test_id at the end, vs before; reference = pretraining's own val_id change over the next 2M steps after its
     best checkpoint (8000 updates on the real, moving buffer).
Mean +- std err over seeds per arm.

    .venv-jax/bin/python -m scripts.goal_conditioned_rl.summarize_adapt_11_2_warm2 --root runs/crl/adapt_11_2_warm2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ARMS = ("baseline", "ctx_critic", "ctx_actor_critic", "oracle_actor_critic")


def mse(xs):
    xs = np.asarray([x for x in xs if x is not None], float)
    if len(xs) == 0:
        return "-"
    se = xs.std(ddof=1) / np.sqrt(len(xs)) if len(xs) > 1 else 0.0
    return f"{xs.mean():.1f} ± {se:.1f}"


def pretrain_ref(src: Path):
    lines = [json.loads(l) for l in open(src / "train.log") if l.startswith("{")]
    best = [l["new_best"] for l in lines if "new_best" in l][-1]
    evals = {l["steps"]: l["val_id_hit10"] for l in lines if l.get("eval")}
    nxt = evals.get(best["steps"] + 2_000_000)
    rounds = [l for l in lines if "round" in l and not l.get("eval") and "ep_len" in l
              and best["round"] - 2 <= l["round"] <= best["round"]]
    fe = json.loads((src / "final_eval.json").read_text())["best"]["summary"]["test_id"]
    return dict(best_steps=best["steps"], val=best["val_hit10"], val_next=nxt, test=fe["hit10"],
                ep_len=np.mean([r["ep_len"] for r in rounds]), drop=np.mean([r["drop_frac"] for r in rounds]),
                chit=np.mean([r["collect_hit10"] for r in rounds]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/crl/adapt_11_2_warm2")
    ap.add_argument("--src", default="runs/crl/jg0_drfeas")
    a = ap.parse_args()
    root, src = Path(a.root), Path(a.src)
    rows, per_run = {}, []
    for arm in ARMS:
        for d in sorted(root.glob(f"{arm}_s[0-9]")):
            f = d / "pretrain_eval.json"
            if not f.exists():
                continue
            p = json.loads(f.read_text())
            ref = pretrain_ref(src / d.name)
            fs = p.get("fill_stats") or []
            w = np.array([x["episodes"] for x in fs], float)
            fill = {k: float(np.average([x[k] for x in fs], weights=w)) if len(fs) else None
                    for k in ("ep_len", "drop_frac", "collect_hit10")}
            b = p.get("before", {})
            chunks = [p.get(f"append_dr_chunk{c}", {}).get("val_id", {}).get("hit10") for c in range(1, 5)]
            last = p.get("append_dr_chunk4", {})
            r = dict(run=d.name, arm=arm,
                     pre_val=100 * ref["val"], re_val=100 * b["val_id"]["hit10"] if b else None,
                     pre_test=100 * ref["test"], re_test=100 * b["test_id"]["hit10"] if b else None,
                     pre_ep_len=ref["ep_len"], fill_ep_len=fill["ep_len"],
                     pre_drop=100 * ref["drop"], fill_drop=100 * fill["drop_frac"] if fill["drop_frac"] is not None else None,
                     pre_chit=100 * ref["chit"],
                     fill_chit=100 * fill["collect_hit10"] if fill["collect_hit10"] is not None else None,
                     dr_val=[None if c is None else 100 * c for c in chunks],
                     dr_test=100 * last["test_id"]["hit10"] if "test_id" in last else None,
                     pre_val_next=None if ref["val_next"] is None else 100 * ref["val_next"])
            r["d_val_dr"] = None if (r["dr_val"][-1] is None or r["re_val"] is None) else r["dr_val"][-1] - r["re_val"]
            r["d_test_dr"] = None if (r["dr_test"] is None or r["re_test"] is None) else r["dr_test"] - r["re_test"]
            r["d_val_pre"] = None if r["pre_val_next"] is None else r["pre_val_next"] - r["pre_val"]
            per_run.append(r)
            rows.setdefault(arm, []).append(r)

    out = ["# 11.2 warm-buffer sanity check (stage 1)", "",
           "hit10 %, mean ± std err over seeds.", "",
           "## 1. Pipeline: checkpoint re-evaluated vs pretraining's own eval (same weights)", "",
           "| arm | val_id pretraining | val_id re-eval | test_id pretraining | test_id re-eval |",
           "|---|---|---|---|---|"]
    for arm, rs in rows.items():
        out.append(f"| {arm} | {mse([r['pre_val'] for r in rs])} | {mse([r['re_val'] for r in rs])} | "
                   f"{mse([r['pre_test'] for r in rs])} | {mse([r['re_test'] for r in rs])} |")
    out += ["", "## 2. Buffer contents: frozen-policy fill vs pretraining collection (rounds best-2..best)", "",
            "| arm | episode length pre / fill | drop % pre / fill | collect hit10 % pre / fill |", "|---|---|---|---|"]
    for arm, rs in rows.items():
        out.append(f"| {arm} | {mse([r['pre_ep_len'] for r in rs])} / {mse([r['fill_ep_len'] for r in rs])} | "
                   f"{mse([r['pre_drop'] for r in rs])} / {mse([r['fill_drop'] for r in rs])} | "
                   f"{mse([r['pre_chit'] for r in rs])} / {mse([r['fill_chit'] for r in rs])} |")
    out += ["", "## 3. Buffer in use: 20k source-sim transitions / 2000 updates on the warm buffer", "",
            "val_id after each 5k chunk; Δ = after − re-eval before. Reference: pretraining's own val_id change "
            "over the 2M steps (8000 updates) after its best checkpoint.", "",
            "| arm | val before | 5k | 10k | 15k | 20k | Δ val (20k) | test before | test 20k | Δ test | "
            "pretraining Δ val (+2M) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, rs in rows.items():
        ch = [mse([r["dr_val"][c] for r in rs]) for c in range(4)]
        out.append(f"| {arm} | {mse([r['re_val'] for r in rs])} | {' | '.join(ch)} | "
                   f"{mse([r['d_val_dr'] for r in rs])} | {mse([r['re_test'] for r in rs])} | "
                   f"{mse([r['dr_test'] for r in rs])} | {mse([r['d_test_dr'] for r in rs])} | "
                   f"{mse([r['d_val_pre'] for r in rs])} |")
    out += ["", "## Per run", "", "| run | val pre / re | test pre / re | Δ val 20k | Δ test 20k | pretraining Δ val +2M |",
            "|---|---|---|---|---|---|"]
    f1 = lambda x: "-" if x is None else f"{x:.1f}"
    for r in per_run:
        out.append(f"| {r['run']} | {f1(r['pre_val'])} / {f1(r['re_val'])} | {f1(r['pre_test'])} / {f1(r['re_test'])} | "
                   f"{f1(r['d_val_dr'])} | {f1(r['d_test_dr'])} | {f1(r['d_val_pre'])} |")
    text = "\n".join(out) + "\n"
    (root / "buffer_check.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
