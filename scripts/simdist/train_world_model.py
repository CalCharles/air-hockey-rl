"""Pretrain the SimDist world model on source-sim data (reference: scripts/train_model.py).

Adam, warmup then cosine 2e-4 -> 1e-4 (SimDist train_model.yaml), batch 512, grad-norm clip 1,
held-out episodes for evaluation. Inputs are augmented for encoder robustness (see
data.augment_batch): half-step history re-timing, puck noise and occlusion holds.

    .venv/bin/python -m scripts.simdist.train_world_model \
        --data runs/simdist/data/clean_seed4.npz --out runs/simdist/wm/clean_seed4
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from scripts.simdist.data import EpisodeStore, WindowSampler, augment_batch
from scripts.simdist.world_model import (SimDistWorldModel, WorldModelConfig, lr_lambda,
                                         save_world_model, world_model_loss)


def add_augment_args(ap):
    ap.add_argument("--p-half-step", type=float, default=0.25,
                    help="fraction of windows re-timed to the 25 ms-spaced, 25 ms-stale history")
    ap.add_argument("--p-noise", type=float, default=0.5)
    ap.add_argument("--noise-std", type=float, default=0.01)
    ap.add_argument("--p-occlusion", type=float, default=0.5)
    ap.add_argument("--occlusion-rate", type=float, default=0.05)


def augment_kwargs(cli) -> dict:
    return dict(p_half_step=cli.p_half_step, p_noise=cli.p_noise, noise_std=cli.noise_std,
                p_occlusion=cli.p_occlusion, occlusion_rate=cli.occlusion_rate)


@torch.no_grad()
def evaluate(model, sampler, n_batches=20, batch_size=1024, aug=None, seed=0):
    model.eval()
    g = torch.Generator(device=sampler.device).manual_seed(seed)
    acc = {}
    for _ in range(n_batches):
        b = sampler.sample(batch_size, g)
        if aug:
            augment_batch(b, generator=g, **aug)
        _, parts = world_model_loss(model, b)
        for k, v in parts.items():
            acc[k] = acc.get(k, 0.0) + float(v) / n_batches
    model.train()
    return acc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--end-lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=5000)
    ap.add_argument("--history-length", type=int, default=5)
    ap.add_argument("--prediction-length", type=int, default=10)
    ap.add_argument("--latent-dim", type=int, default=128)
    ap.add_argument("--no-done-head", action="store_true", help="exact SimDist heads (no termination model)")
    ap.add_argument("--eval-fraction", type=float, default=0.02)
    ap.add_argument("--eval-interval", type=int, default=5000)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-compile", action="store_true")
    add_augment_args(ap)
    cli = ap.parse_args()

    torch.manual_seed(cli.seed)
    out = Path(cli.out)
    out.mkdir(parents=True, exist_ok=True)
    store, data_meta = EpisodeStore.load(cli.data)
    rng = np.random.default_rng(cli.seed)
    perm = rng.permutation(len(store))
    n_eval = max(1, int(len(store) * cli.eval_fraction))
    cfg = WorldModelConfig(history_length=cli.history_length, prediction_length=cli.prediction_length,
                           latent_dim=cli.latent_dim, use_done_head=not cli.no_done_head)
    train = WindowSampler(store, cfg.history_length, cfg.prediction_length, cli.device, perm[n_eval:])
    held = WindowSampler(store, cfg.history_length, cfg.prediction_length, cli.device, perm[:n_eval])
    print(f"{store.num_steps} steps, {len(store)} episodes; train windows {train.num_windows}, "
          f"held-out {held.num_windows}", flush=True)

    model = SimDistWorldModel(cfg).to(cli.device)
    model.scaler.fit(train.obs, train.rewards, train.values)
    print(f"params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M; value label mean "
          f"{float(model.scaler.val_mean):.2f} std {float(model.scaler.val_std):.2f}", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=cli.lr, fused=True)
    loss_fn = (lambda b: world_model_loss(model, b)) if cli.no_compile else torch.compile(lambda b: world_model_loss(model, b))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(cli.warmup, cli.steps, cli.end_lr / cli.lr))
    writer = SummaryWriter(out)
    aug = augment_kwargs(cli)
    meta = {"data": cli.data, "data_meta": data_meta, "gamma": data_meta["gamma"], "args": vars(cli)}
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    best, t0, log = float("inf"), time.time(), []
    for step in range(1, cli.steps + 1):
        b = augment_batch(train.sample(cli.batch_size), **aug)
        loss, parts = loss_fn(b)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 200 == 0:
            for k, v in parts.items():
                writer.add_scalar(f"train/{k}", float(v), step)
            writer.add_scalar("train/loss", loss.item(), step)
        if step % cli.eval_interval == 0 or step == cli.steps:
            ev_clean = evaluate(model, held)
            ev_aug = evaluate(model, held, aug=aug)
            for k, v in ev_clean.items():
                writer.add_scalar(f"eval_clean/{k}", v, step)
            for k, v in ev_aug.items():
                writer.add_scalar(f"eval_aug/{k}", v, step)
            score = sum(cfg.loss_weights[k] * v for k, v in ev_aug.items())
            log.append({"step": step, "clean": ev_clean, "aug": ev_aug})
            save_world_model(out / "last.pt", model, meta | {"step": step})
            if score < best:
                best = score
                save_world_model(out / "best.pt", model, meta | {"step": step})
            print(f"step {step} ({(time.time() - t0) / step * 1000:.1f} ms/it) held-out aug: "
                  + " ".join(f"{k} {v:.4f}" for k, v in ev_aug.items()), flush=True)
            (out / "eval_log.json").write_text(json.dumps(log, indent=1))
    writer.close()


if __name__ == "__main__":
    main()
