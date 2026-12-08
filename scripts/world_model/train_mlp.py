"""MLP world model on real-robot transitions, 5-fold CV by episode + held-out wsshift set.

    python -m scripts.world_model.train_mlp --build            # cache arrays + folds
    python -m scripts.world_model.train_mlp --fold K --gpu G   # train one fold
    python -m scripts.world_model.train_mlp --summarize        # metrics over folds

Input: 432-dim actor state + action (434). Output: next paddle (x, y) and puck (x, y), predicted
as a change from the current frame. Loss: MSE on z-scored targets, puck terms masked where the puck
is occluded at t+1. Reported MSE is in metres^2 on positions. Model selection / early stopping on
the fold's validation episodes only; holdout is logged for viewing, never used for selection.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from scripts.world_model import data as D

OUT = "runs/world_model/mlp_hist50"
CACHE = os.path.join(OUT, "cache.npz")
NAMES = ["paddle_x", "paddle_y", "puck_x", "puck_y"]


class MLP(nn.Module):
    def __init__(self, in_dim=D.IN_DIM, out_dim=D.OUT_DIM, hidden=256, layers=3):
        super().__init__()
        mods, d = [], in_dim
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        mods.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*mods)
        for name in ("x_mean", "x_std", "y_mean", "y_std"):
            self.register_buffer(name, torch.zeros(in_dim if name[0] == "x" else out_dim))

    def forward(self, x):  # raw input -> normalized delta
        return self.net((x - self.x_mean) / self.x_std)

    def predict_next(self, x, cur):  # raw input, current positions -> next positions (m)
        return cur + self.forward(x) * self.y_std + self.y_mean


def build():
    os.makedirs(OUT, exist_ok=True)
    tr = D.load_roots(D.TRAIN_ROOTS)
    ho = D.load_roots(D.HOLDOUT_ROOTS)
    Xt, Yt, Ct, Mt, et = D.build(tr)
    Xh, Yh, Ch, Mh, eh = D.build(ho)
    lens = [e.n_transitions for e in tr]
    fold_of_ep = D.balanced_folds(lens, 5, seed=0)
    np.savez_compressed(CACHE, Xt=Xt, Yt=Yt, Ct=Ct, Mt=Mt, et=et, Xh=Xh, Yh=Yh, Ch=Ch, Mh=Mh, eh=eh, fold_of_ep=fold_of_ep)
    meta = dict(
        train_episodes=[dict(src=e.src, n=e.n_transitions, paired_reset=e.paired_reset, fold=int(f)) for e, f in zip(tr, fold_of_ep)],
        holdout_episodes=[dict(src=e.src, n=e.n_transitions, paired_reset=e.paired_reset) for e in ho],
        n_train=int(len(Xt)), n_holdout=int(len(Xh)),
        fold_sizes=[int((fold_of_ep[et] == k).sum()) for k in range(5)],
        fold_episodes=[int((fold_of_ep == k).sum()) for k in range(5)],
    )
    json.dump(meta, open(os.path.join(OUT, "dataset.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in meta.items() if "episodes" not in k or k == "fold_episodes"}, indent=1))
    print("unpaired train eps:", sum(e.paired_reset is None for e in tr), " unpaired holdout eps:", sum(e.paired_reset is None for e in ho))


def masked_mse_m2(pred, y, m):
    se = (pred - y) ** 2 * m
    per = se.sum(0) / m.sum(0).clamp_min(1)
    return (se.sum() / m.sum()).item(), per.cpu().numpy()


def evaluate(model, X, Y, C, M, bs=8192):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            preds.append(model.predict_next(X[i:i + bs], C[i:i + bs]))
    model.train()
    p = torch.cat(preds)
    return masked_mse_m2(p, Y, M) + (p,)


def train_fold(k, gpu, max_epochs=5000, patience=100, lr=1e-3, bs=512, seed=0):
    from torch.utils.tensorboard import SummaryWriter

    torch.manual_seed(seed + k)
    np.random.seed(seed + k)
    dev = torch.device(f"cuda:{gpu}")
    z = np.load(CACHE)
    tr_mask = z["fold_of_ep"][z["et"]] != k
    T = lambda a: torch.tensor(a, device=dev)
    Xtr, Ytr, Ctr, Mtr = (T(z[n][tr_mask]) for n in ("Xt", "Yt", "Ct", "Mt"))
    Xva, Yva, Cva, Mva = (T(z[n][~tr_mask]) for n in ("Xt", "Yt", "Ct", "Mt"))
    Xho, Yho, Cho, Mho = (T(z[n]) for n in ("Xh", "Yh", "Ch", "Mh"))

    model = MLP().to(dev)
    dtr = Ytr - Ctr
    model.x_mean.copy_(Xtr.mean(0)); xs = Xtr.std(0); model.x_std.copy_(torch.where(xs < 1e-8, torch.ones_like(xs), xs))
    # target stats over unmasked entries only
    msum = Mtr.sum(0)
    ym = (dtr * Mtr).sum(0) / msum
    ys = torch.sqrt((((dtr - ym) ** 2) * Mtr).sum(0) / msum)
    model.y_mean.copy_(ym); model.y_std.copy_(ys)
    Ztr = (dtr - ym) / ys

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=30, min_lr=1e-6)
    run_dir = os.path.join(OUT, "tb", f"fold{k}")
    w = SummaryWriter(run_dir)
    best, best_ep, best_state = float("inf"), -1, None
    n = len(Xtr)
    t0 = time.time()
    for ep in range(max_epochs):
        perm = torch.randperm(n, device=dev)
        tot, cnt = 0.0, 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            out = model(Xtr[idx])
            m = Mtr[idx]
            loss = (((out - Ztr[idx]) ** 2) * m).sum() / m.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * m.sum().item(); cnt += m.sum().item()
        tr_mse, tr_per, _ = evaluate(model, Xtr, Ytr, Ctr, Mtr)
        va_mse, va_per, _ = evaluate(model, Xva, Yva, Cva, Mva)
        ho_mse, ho_per, _ = evaluate(model, Xho, Yho, Cho, Mho)
        sched.step(va_mse)
        w.add_scalar("loss_normalized/train", tot / cnt, ep)
        w.add_scalar("mse_m2/train", tr_mse, ep)
        w.add_scalar("mse_m2/val", va_mse, ep)
        w.add_scalar("mse_m2/holdout", ho_mse, ep)
        for j, nm in enumerate(NAMES):
            w.add_scalar(f"rmse_cm_val/{nm}", 100 * np.sqrt(va_per[j]), ep)
            w.add_scalar(f"rmse_cm_holdout/{nm}", 100 * np.sqrt(ho_per[j]), ep)
        w.add_scalar("lr", opt.param_groups[0]["lr"], ep)
        if va_mse < best * (1 - 1e-4):
            best, best_ep = va_mse, ep
            best_state = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
        if ep % 25 == 0:
            print(f"fold{k} ep{ep} train {tr_mse:.3e} val {va_mse:.3e} hold {ho_mse:.3e} best {best:.3e}@{best_ep} lr {opt.param_groups[0]['lr']:.1e} {time.time()-t0:.0f}s", flush=True)
        if ep - best_ep >= patience:
            break
    model.load_state_dict(best_state)
    tr_mse, tr_per, _ = evaluate(model, Xtr, Ytr, Ctr, Mtr)
    va_mse, va_per, _ = evaluate(model, Xva, Yva, Cva, Mva)
    ho_mse, ho_per, ho_pred = evaluate(model, Xho, Yho, Cho, Mho)
    # copy-last-frame baseline (predict no motion) for scale
    base_va = masked_mse_m2(Cva, Yva, Mva)[0]
    base_ho = masked_mse_m2(Cho, Yho, Mho)[0]
    res = dict(fold=k, best_epoch=best_ep, stopped_epoch=ep, n_train=int(n), n_val=int(len(Xva)),
               train_mse=tr_mse, val_mse=va_mse, holdout_mse=ho_mse,
               val_per=va_per.tolist(), holdout_per=ho_per.tolist(),
               val_copy_baseline=base_va, holdout_copy_baseline=base_ho, minutes=(time.time() - t0) / 60)
    os.makedirs(os.path.join(OUT, "models"), exist_ok=True)
    torch.save(model.state_dict(), os.path.join(OUT, "models", f"fold{k}.pt"))
    np.save(os.path.join(OUT, "models", f"fold{k}_holdout_pred.npy"), ho_pred.cpu().numpy())
    json.dump(res, open(os.path.join(OUT, "models", f"fold{k}.json"), "w"), indent=1)
    w.close()
    print("DONE", json.dumps(res), flush=True)


def summarize():
    z = np.load(CACHE)
    rs = [json.load(open(os.path.join(OUT, "models", f"fold{k}.json"))) for k in range(5)]
    se = lambda v: float(np.std(v, ddof=1) / np.sqrt(len(v)))
    out = {}
    for key in ("train_mse", "val_mse", "holdout_mse"):
        v = [r[key] for r in rs]
        out[key] = dict(mean=float(np.mean(v)), sem=se(v), per_fold=v)
    for key in ("val_per", "holdout_per"):
        v = np.array([r[key] for r in rs])
        out[key + "_rmse_cm"] = {nm: dict(mean=float(np.mean(100 * np.sqrt(v[:, j]))), sem=se(100 * np.sqrt(v[:, j]))) for j, nm in enumerate(NAMES)}
    P = np.mean([np.load(os.path.join(OUT, "models", f"fold{k}_holdout_pred.npy")) for k in range(5)], axis=0)
    Y, M = z["Yh"], z["Mh"]
    sq = (P - Y) ** 2 * M
    out["ensemble_holdout_mse"] = float(sq.sum() / M.sum())
    out["ensemble_holdout_rmse_cm"] = {nm: float(100 * np.sqrt(sq[:, j].sum() / M[:, j].sum())) for j, nm in enumerate(NAMES)}
    out["copy_last_frame_baseline"] = dict(val=float(np.mean([r["val_copy_baseline"] for r in rs])), holdout=rs[0]["holdout_copy_baseline"])
    out["best_epochs"] = [r["best_epoch"] for r in rs]
    out["stopped_epochs"] = [r["stopped_epoch"] for r in rs]
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--fold", type=int)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if a.build:
        build()
    if a.fold is not None:
        train_fold(a.fold, a.gpu)
    if a.summarize:
        summarize()
