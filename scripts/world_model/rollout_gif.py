"""Open-loop world-model rollouts on held-out real episodes.

The model is seeded with the real state at the start, then fed the logged actions; every
predicted frame (paddle, puck; occluded flag 0) is appended to both the 5-frame obs and the
50-step window, exactly as the deployed HistoryAgent would build its state. The real data are
never fed back in.

    python -m scripts.world_model.rollout_gif --horizon-eval              # error vs horizon, all holdout
    python -m scripts.world_model.rollout_gif --gif --episode 0 --steps 300

The predictor is the mean of the 5 fold models (the ensemble), or one fold with --fold K.
"""

from __future__ import annotations

import argparse
import json
import os

import cv2
import imageio.v2 as imageio
import numpy as np
import torch

from scripts.world_model import data as D
from scripts.world_model.train_mlp import CACHE, MLP, OUT

PADDLE_R, PUCK_R = 0.0508, 0.03175
X_RANGE, Y_RANGE = (-0.97, 0.97), (-0.45, 0.45)  # table, observation frame (robot end at +x)


def load_models(dev, fold=None):
    ks = range(5) if fold is None else [fold]
    ms = []
    for k in ks:
        m = MLP().to(dev)
        m.load_state_dict(torch.load(os.path.join(OUT, "models", f"fold{k}.pt"), map_location=dev))
        ms.append(m.eval())
    return ms


@torch.no_grad()
def predict(models, x, cur):
    return torch.stack([m.predict_next(x, cur) for m in models]).mean(0)


def advance(state, action, pos):
    """Batched StateBuilder.step on flat 432-dim states. pos: (B, 4) predicted paddle xy, puck xy."""
    B = state.shape[0]
    pad = state[:, 0:15].reshape(B, 5, 3)
    puk = state[:, 15:30].reshape(B, 5, 3)
    win = state[:, 30:430].reshape(B, 50, 8)
    newest = torch.cat([pad[:, -1], puk[:, -1]], dim=1)
    win = torch.cat([win[:, 1:], torch.cat([newest, action], 1)[:, None]], 1)
    z = torch.zeros(B, 1, device=state.device)
    pad = torch.cat([pad[:, 1:], torch.cat([pos[:, 0:2], z], 1)[:, None]], 1)
    puk = torch.cat([puk[:, 1:], torch.cat([pos[:, 2:4], z], 1)[:, None]], 1)
    return torch.cat([pad.reshape(B, 15), puk.reshape(B, 15), win.reshape(B, 400), action], 1)


def current_pos(state):
    return torch.stack([state[:, 12], state[:, 13], state[:, 27], state[:, 28]], 1)


@torch.no_grad()
def rollout(models, state0, actions):
    """state0 (B, 432), actions (B, H, 2) -> predicted positions (B, H, 4)."""
    s, out = state0, []
    for h in range(actions.shape[1]):
        a = actions[:, h]
        p = predict(models, torch.cat([s, a], 1), current_pos(s))
        out.append(p)
        s = advance(s, a, p)
    return torch.stack(out, 1)


def horizon_eval(models, dev, H=50, stride=10):
    z = np.load(CACHE)
    X, Y, M, eh = z["Xh"], z["Yh"], z["Mh"], z["eh"]
    starts = [i for i in range(0, len(X), stride) if i + H <= len(X) and eh[i + H - 1] == eh[i]]
    st = torch.tensor(X[starts, :432], device=dev)
    idx = np.array(starts)[:, None] + np.arange(H)[None]
    acts = torch.tensor(X[idx, 432:434], device=dev)
    pred = rollout(models, st, acts).cpu().numpy()
    err = pred - Y[idx]
    m = M[idx]
    paddle = np.linalg.norm(err[..., 0:2], axis=-1)
    puck = np.linalg.norm(err[..., 2:4], axis=-1)
    pm = m[..., 2] > 0
    res = {"n_starts": len(starts), "stride": stride, "horizons": {}}
    for h in (1, 2, 5, 10, 25, 50):
        if h > H:
            continue
        j = h - 1
        pv = puck[:, j][pm[:, j]]
        res["horizons"][h] = dict(
            mse_m2=float(((err[:, j] ** 2) * m[:, j]).sum() / m[:, j].sum()),
            paddle_err_cm=dict(mean=float(100 * paddle[:, j].mean()), sem=float(100 * paddle[:, j].std(ddof=1) / np.sqrt(len(paddle)))),
            puck_err_cm=dict(mean=float(100 * pv.mean()), sem=float(100 * pv.std(ddof=1) / np.sqrt(len(pv)))),
        )
    return res


# ------------------------------------------------------------------ gif
def to_px(x, y, scale, W, H):
    # robot end (+x) at the bottom, +y to the right
    u = int(round((y - Y_RANGE[0]) * scale))
    v = int(round((x - X_RANGE[0]) * scale))
    return u, v


def draw_frame(real, pred, occ, step, scale=330):
    W = int((Y_RANGE[1] - Y_RANGE[0]) * scale)
    Hh = int((X_RANGE[1] - X_RANGE[0]) * scale)
    pad_top = 58
    img = np.full((Hh + pad_top, W, 3), 245, np.uint8)
    tab = img[pad_top:]
    cv2.rectangle(tab, (2, 2), (W - 3, Hh - 3), (60, 60, 60), 2)
    cv2.line(tab, (0, Hh // 2), (W, Hh // 2), (200, 200, 200), 1)
    blue, red = (200, 90, 20), (40, 40, 210)  # BGR
    ghost = tab.copy()
    cv2.circle(ghost, to_px(pred[0], pred[1], scale, W, Hh), int(PADDLE_R * scale), blue, -1, cv2.LINE_AA)
    cv2.circle(ghost, to_px(pred[2], pred[3], scale, W, Hh), int(PUCK_R * scale), red, -1, cv2.LINE_AA)
    cv2.addWeighted(ghost, 0.3, tab, 0.7, 0, dst=tab)
    cv2.circle(tab, to_px(pred[0], pred[1], scale, W, Hh), int(PADDLE_R * scale), blue, 1, cv2.LINE_AA)
    cv2.circle(tab, to_px(pred[2], pred[3], scale, W, Hh), int(PUCK_R * scale), red, 1, cv2.LINE_AA)
    cv2.circle(tab, to_px(real[0], real[1], scale, W, Hh), int(PADDLE_R * scale), blue, -1, cv2.LINE_AA)
    if occ:
        cv2.circle(tab, to_px(real[2], real[3], scale, W, Hh), int(PUCK_R * scale), red, 2, cv2.LINE_AA)
    else:
        cv2.circle(tab, to_px(real[2], real[3], scale, W, Hh), int(PUCK_R * scale), red, -1, cv2.LINE_AA)
    cv2.putText(tab, "robot end", (W // 2 - 34, Hh - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1, cv2.LINE_AA)
    pe = 100 * np.linalg.norm(real[0:2] - pred[0:2])
    ke = 100 * np.linalg.norm(real[2:4] - pred[2:4])
    cv2.putText(img, f"step {step}  t={step * 0.05:.2f}s  (open loop)", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, f"paddle err {pe:4.1f} cm   puck err {ke:5.1f} cm" + ("  [puck occluded]" if occ else ""), (6, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, "solid = real robot   ghost = world model", (6, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (90, 90, 90), 1, cv2.LINE_AA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def make_gif(models, dev, episode, steps, path, start=0):
    z = np.load(CACHE)
    X, Y, eh = z["Xh"], z["Yh"], z["eh"]
    rows = np.where(eh == episode)[0]
    rows = rows[start:start + steps]
    st = torch.tensor(X[rows[:1], :432], device=dev)
    acts = torch.tensor(X[rows, 432:434][None], device=dev)
    pred = rollout(models, st, acts)[0].cpu().numpy()
    real = Y[rows]
    # occluded flag of the real puck at t+1 = newest puck flag of the next row's state
    occ = np.r_[X[rows[1:], 29], X[rows[-1], 29]] > 0.5
    frames = [draw_frame(real[i], pred[i], occ[i], start + i + 1) for i in range(len(rows))]
    imageio.mimsave(path, frames, duration=50, loop=0)  # ms per frame (20 fps, real time)
    e_pad = 100 * np.linalg.norm(real[:, :2] - pred[:, :2], axis=1)
    e_puck = 100 * np.linalg.norm(real[:, 2:] - pred[:, 2:], axis=1)
    return dict(path=path, episode=int(episode), start=start, steps=len(rows),
                paddle_err_cm_at=[float(e_pad[min(h, len(e_pad)) - 1]) for h in (10, 50, 100, len(e_pad))],
                puck_err_cm_at=[float(e_puck[min(h, len(e_puck)) - 1]) for h in (10, 50, 100, len(e_puck))])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon-eval", action="store_true")
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()
    dev = torch.device(f"cuda:{a.gpu}")
    models = load_models(dev, a.fold)
    if a.horizon_eval:
        r = horizon_eval(models, dev)
        json.dump(r, open(os.path.join(OUT, "horizon_eval.json"), "w"), indent=1)
        print(json.dumps(r, indent=1))
    if a.gif:
        os.makedirs(os.path.join(OUT, "gifs"), exist_ok=True)
        p = os.path.join(OUT, "gifs", f"holdout_ep{a.episode}_start{a.start}_{a.steps}steps.gif")
        print(json.dumps(make_gif(models, dev, a.episode, a.steps, p, a.start)))
