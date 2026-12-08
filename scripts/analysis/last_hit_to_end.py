"""Last successful hit -> episode end on real-robot episodes: step counts and GIFs.

A successful hit is an accepted juggle of ``scripts/td3/helper/juggle_counter.py`` (contact +
long-term puck-x direction flip, 30-frame cooldown); frames on the detector's fixed false
positive (``scripts/world_model/data.GHOST_XY``) are treated as occluded.

    python -m scripts.analysis.last_hit_to_end --gif <episode.hdf5> [--pre 15] [--label TEXT]

Each GIF frame: camera image (top) and a top-down plot of the logged paddle / puck positions in
the same orientation (robot end on the right), starting ``--pre`` steps before the last hit.
"""

from __future__ import annotations

import argparse
import os

import cv2
import h5py
import imageio.v2 as imageio
import numpy as np

from scripts.td3.helper import juggle_counter as J
from scripts.world_model.data import GHOST_RADIUS, GHOST_XY

PADDLE_R, PUCK_R = J.PADDLE_RADIUS, J.PUCK_RADIUS
X_RANGE, Y_RANGE = (-0.97, 0.97), (-0.45, 0.45)


def hit_frames(paddle_xy, puck_xy, occluded):
    occ = occluded.copy() | np.all(np.abs(puck_xy - GHOST_XY) < GHOST_RADIUS, axis=1)
    d = np.linalg.norm(paddle_xy - puck_xy, axis=1)
    d[occ] = np.inf
    hits, last = [], -10**9
    for t in J._find_contact_event_centers(d):
        if J._classify_event(t, puck_xy[:, 0], len(d)) == "juggle" and t - last >= J.COOLDOWN_FRAMES:
            hits.append(t)
            last = t
    return hits


def _plot(paddle, puck, occ, trail_pad, trail_puck, flash, scale=250):
    W = int((X_RANGE[1] - X_RANGE[0]) * scale)
    H = int((Y_RANGE[1] - Y_RANGE[0]) * scale)
    img = np.full((H, W, 3), 245, np.uint8)
    px = lambda x, y: (int(round((x - X_RANGE[0]) * scale)), int(round((Y_RANGE[1] - y) * scale)))
    cv2.rectangle(img, (1, 1), (W - 2, H - 2), (60, 60, 60), 2)
    cv2.line(img, (W // 2, 0), (W // 2, H), (205, 205, 205), 1)
    red, blue = (210, 40, 40), (20, 90, 200)  # RGB
    for i in range(1, len(trail_puck)):
        cv2.line(img, px(*trail_puck[i - 1]), px(*trail_puck[i]), (240, 170, 170), 2, cv2.LINE_AA)
    for i in range(1, len(trail_pad)):
        cv2.line(img, px(*trail_pad[i - 1]), px(*trail_pad[i]), (160, 190, 235), 2, cv2.LINE_AA)
    cv2.circle(img, px(*paddle), int(PADDLE_R * scale), blue, -1, cv2.LINE_AA)
    cv2.circle(img, px(*puck), int(PUCK_R * scale), red, 2 if occ else -1, cv2.LINE_AA)
    if flash:
        cv2.circle(img, px(*paddle), int(PADDLE_R * scale) + 8, (255, 170, 0), 3, cv2.LINE_AA)
    cv2.putText(img, "robot", (W - 52, H // 2 + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 120, 120), 1, cv2.LINE_AA)
    return img


def make_gif(path_h5, out, pre=15, label="", trail=20):
    with h5py.File(path_h5, "r") as h:
        pad = np.asarray(h["pose"][:, :2], float)
        pk = np.asarray(h["puck"][:, :3], float)
        hits = hit_frames(pad, pk[:, :2], pk[:, 2] > 0.5)
        if not hits:
            raise SystemExit(f"no successful hit in {path_h5}")
        t0 = max(0, hits[-1] - pre)
        T = len(pad)
        imgs = np.asarray(h["train_img"][t0:T])
    last = hits[-1]
    frames = []
    for i, t in enumerate(range(t0, T)):
        cam = cv2.cvtColor(imgs[i], cv2.COLOR_BGR2RGB)
        cam = cv2.resize(cam, (485, int(485 * cam.shape[0] / cam.shape[1])), interpolation=cv2.INTER_LINEAR)
        occ = pk[t, 2] > 0.5
        plot = _plot(pad[t], pk[t, :2], occ, pad[max(t0, t - trail):t + 1], pk[max(t0, t - trail):t + 1][pk[max(t0, t - trail):t + 1, 2] < 0.5, :2],
                     flash=abs(t - last) <= 2)
        head = np.full((54, 485, 3), 255, np.uint8)
        since = t - last
        status = f"{-since} steps before last hit" if since < 0 else ("LAST HIT" if since == 0 else f"{since} steps after last hit ({since * 0.05:.2f} s)")
        cv2.putText(head, label[:62], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(head, f"step {t}/{T - 1}   {status}" + ("   [puck occluded]" if occ else ""), (6, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (200, 90, 0) if since == 0 else (0, 0, 0), 1, cv2.LINE_AA)
        if t == T - 1:
            cv2.putText(head, "EPISODE END", (385, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 0, 0), 1, cv2.LINE_AA)
        frames.append(np.concatenate([head, cam, plot], 0))
    frames += [frames[-1]] * 20  # hold the final frame for 1 s
    imageio.mimsave(out, frames, duration=50, loop=0)  # ms per frame (20 fps, real time)
    return dict(out=out, last_hit=last, end=T - 1, gap=T - 1 - last, n_hits=len(hits))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gif", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pre", type=int, default=15)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    print(make_gif(a.gif, a.out, a.pre, a.label))
