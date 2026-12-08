"""SimDist online adaptation in the target sim (paper Algorithm 1; reference scripts/finetune_model.py).

Round 0 collects `--episodes-per-round` MPPI episodes with the pretrained world model (zero-shot).
After every collection the dynamics transformer -- and nothing else -- is finetuned on *all*
target data so far with the latent-prediction loss (targets: the frozen encoder applied to the
target's future observations). Encoder, history encoder, reward, value, done and policy heads
stay frozen, so the planner keeps the simulator's reward / value signals while its dynamics
become the target's. Finetuning runs until the held-out latent loss stops improving (or
`--finetune-steps`), keeping the best step. The collection of round r is also the on-policy
evaluation of the model finetuned after round r-1. No target rewards are used for training.

    .venv/bin/python -m scripts.simdist.adapt_online --wm runs/simdist/wm/clean_seed4/best.pt \
        --out runs/simdist/adapt/clean_seed4 --rounds 10 --episodes-per-round 10 --horizon 2000
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from scripts.simdist.common import load_air_hockey_config
from scripts.simdist.data import EpisodeStore, WindowSampler
from scripts.simdist.evaluate import add_mppi_args, mppi_config, resolve_env
from scripts.simdist.planner import MPPIAgent
from scripts.simdist.rollout import format_summary, run_episodes, summarize
from scripts.simdist.world_model import dynamics_parameters, load_world_model, save_world_model, world_model_loss

LATENT_ONLY = {"latent_dynamics": 1.0}


@torch.no_grad()
def latent_loss(model, sampler, n=8, bs=512, seed=0):
    g = torch.Generator(device=sampler.device).manual_seed(seed)
    return float(np.mean([float(world_model_loss(model, sampler.sample(bs, g), LATENT_ONLY)[1]["latent_dynamics"])
                          for _ in range(n)]))


def finetune(model, store: EpisodeStore, cli, round_idx: int, writer) -> dict:
    """Dynamics-only finetuning with early stopping on held-out target episodes."""
    H, T = model.cfg.history_length, model.cfg.prediction_length
    rng = np.random.default_rng(cli.seed + round_idx)
    perm = rng.permutation(len(store))
    n_val = max(1, int(round(len(store) * cli.val_fraction)))
    train = WindowSampler(store, H, T, cli.device, perm[n_val:])
    val = WindowSampler(store, H, T, cli.device, perm[:n_val])
    params, names = dynamics_parameters(model, cli.trainable)
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    model.eval()  # frozen parts deterministic
    for n_, mod in model.named_modules():
        if any(n_ == t or n_.startswith(t + ".") for t in cli.trainable):
            mod.train()
    opt = torch.optim.Adam(params, lr=cli.lr)
    before_train, before_val = latent_loss(model, train), latent_loss(model, val)
    best_val, best_state, best_step, bad = before_val, copy.deepcopy(model.state_dict()), 0, 0
    for step in range(1, cli.finetune_steps + 1):
        loss, _ = world_model_loss(model, train.sample(cli.batch_size), LATENT_ONLY)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % cli.val_interval == 0:
            model.eval()
            v = latent_loss(model, val)
            for n_, mod in model.named_modules():
                if any(n_ == t or n_.startswith(t + ".") for t in cli.trainable):
                    mod.train()
            writer.add_scalar(f"finetune_round{round_idx}/val_latent", v, step)
            if v < best_val - 1e-5:
                best_val, best_state, best_step, bad = v, copy.deepcopy(model.state_dict()), step, 0
            else:
                bad += 1
                if bad >= cli.patience:
                    break
    model.load_state_dict(best_state)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return {"trainable": f"{len(names)} tensors under {cli.trainable}", "steps_run": step, "best_step": best_step,
            "train_windows": train.num_windows, "val_windows": val.num_windows,
            "latent_train_before": before_train, "latent_val_before": before_val,
            "latent_train_after": latent_loss(model, train), "latent_val_after": best_val}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wm", required=True, help="pretrained world model (train_world_model.py best.pt)")
    ap.add_argument("--env", default="target", help="target | source | path to a sim config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rounds", type=int, default=10, help="finetuning rounds J (J+1 collections incl. zero-shot)")
    ap.add_argument("--episodes-per-round", type=int, default=10, help="M MPPI episodes per collection")
    ap.add_argument("--horizon", type=int, default=2000, help="episode cap in the target")
    ap.add_argument("--offline-data", nargs="*", default=[], help="extra target EpisodeStores loaded into D_real first")
    ap.add_argument("--trainable", nargs="+", default=["dynamics"],
                    help="parameter prefixes finetuned (SimDist: the dynamics transformer only)")
    ap.add_argument("--finetune-steps", type=int, default=5000, help="max gradient steps per round")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--val-fraction", type=float, default=0.1)
    ap.add_argument("--val-interval", type=int, default=250)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed-base", type=int, default=700000, help="episode seeds: seed_base + round * 1000 + i")
    ap.add_argument("--device", default="cuda:0")
    add_mppi_args(ap)
    cli = ap.parse_args()
    torch.manual_seed(cli.seed)
    torch.set_num_threads(4)

    out = Path(cli.out)
    out.mkdir(parents=True, exist_ok=True)
    model, meta = load_world_model(cli.wm, cli.device)
    cfg = load_air_hockey_config(resolve_env(cli.env))
    d_real = EpisodeStore()
    for path in cli.offline_data:
        d_real.extend(EpisodeStore.load(path)[0])
    writer = SummaryWriter(out)
    log = []
    (out / "args.json").write_text(json.dumps(vars(cli), indent=1))
    for r in range(cli.rounds + 1):
        t0 = time.time()
        agent = MPPIAgent(model, cli.device, mppi_config(cli), discount=meta["gamma"], seed=cli.seed * 1000 + r)
        seeds = range(cli.seed_base + 1000 * r, cli.seed_base + 1000 * r + cli.episodes_per_round)
        rows = run_episodes(agent, cfg, seeds, cli.horizon, store=d_real)
        summary = summarize(rows)
        label = "zero-shot" if r == 0 else f"after finetune {r}"
        print(format_summary(f"round {r} ({label})", summary) + f"  [{time.time() - t0:.0f}s]", flush=True)
        for k in ("steps", "juggles", "contacts", "return", "reached_horizon"):
            writer.add_scalar(f"online/{k}", summary[k][0], r)
        entry = {"round": r, "label": label, "collect": summary, "episodes": rows,
                 "d_real_episodes": len(d_real), "d_real_steps": d_real.num_steps}
        if r < cli.rounds:
            t1 = time.time()
            entry["finetune"] = finetune(model, d_real, cli, r, writer)
            ft = entry["finetune"]
            print(f"  finetune {r}: latent val {ft['latent_val_before']:.4f} -> {ft['latent_val_after']:.4f} "
                  f"(train {ft['latent_train_before']:.4f} -> {ft['latent_train_after']:.4f}), "
                  f"best step {ft['best_step']}/{ft['steps_run']}, D_real {d_real.num_steps} steps  "
                  f"[{time.time() - t1:.0f}s]", flush=True)
            writer.add_scalar("finetune/latent_val_after", ft["latent_val_after"], r)
            save_world_model(out / f"wm_round{r + 1}.pt", model, meta | {"adapted_rounds": r + 1})
        log.append(entry)
        (out / "log.json").write_text(json.dumps(log, indent=1))
        d_real.save(out / "d_real.npz", {"source_wm": cli.wm, "env": cli.env})
    writer.close()


if __name__ == "__main__":
    main()
