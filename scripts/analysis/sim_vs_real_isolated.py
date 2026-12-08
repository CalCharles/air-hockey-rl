"""Does the new sim reproduce the real paddle and the real puck? Each tested in isolation.

Sim under test: ``configs/new_juggle/sysid_v2_hist4_realplant.yaml`` + 2 control steps of action
latency (the "new sim"), with noise and terminations off. Data: all real-robot episode HDF5s
(``scripts/world_model/data.py`` roots), frames in the policy's observation frame.

Paddle (puck made a sensor, so it cannot push the paddle):
  * whole episode: start from the real paddle state before the first action, replay every logged
    action open loop, compare positions step by step;
  * horizon test: every ``--stride`` steps, sync the sim to the real paddle for ``--warmup`` steps
    (logged actions applied, position/velocity overwritten with the real ones after each step, so
    the command filter, PID integral and latency queue carry the real history), then run
    ``--horizon`` steps open loop;
  * last-hit windows: the same, starting at each episode's last successful hit, to its end.

Puck (paddle made a sensor): split each episode at real paddle-puck contacts (centre distance
< ``juggle_counter.CONTACT_THRESH``); in each contact-free segment place the sim puck at the real
start state (position + velocity from a fit to the first 4 real frames with the sim's gravity)
and let it fly; compare with the real puck at the real timestamps (sim trajectory interpolated).
Occluded frames and the detector's ghost point are skipped.

    python -m scripts.analysis.sim_vs_real_isolated --run           # all metrics -> runs/analysis/sim_vs_real/
    python -m scripts.analysis.sim_vs_real_isolated --gifs          # example GIFs
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np

from scripts.td3.helper import juggle_counter as J
from scripts.world_model import data as D

SIM_CONFIG = "configs/new_juggle/sysid_v2_hist4_realplant.yaml"
LATENCY = 2
OUT = "runs/analysis/sim_vs_real"
HORIZON = 67  # mean steps from the last successful hit to episode end (real data, 2026-11-04)
DT = 0.05
SIDE_Y, END_X = 0.400, 0.9334  # sim puck-centre wall lines, observation frame
GRAV = np.array([0.73, 0.0])  # sim gravity on the puck, observation frame (toward the robot end)
REPORT_H = (1, 5, 10, 25, 50, 67)


# ---------------------------------------------------------------- data
def load_episodes():
    eps = []
    for roots, split in ((D.TRAIN_ROOTS, "train"), (D.HOLDOUT_ROOTS, "holdout")):
        for r in roots:
            runs = sorted({f.split("/episode_hdf5/")[0] for f in __import__("glob").glob(f"{D.DATA}/{r}/**/episode_hdf5/**/*.hdf5", recursive=True)})
            for run in runs:
                for e in D.load_run(run):
                    with h5py.File(e.src, "r") as h:
                        vel = np.asarray(h["paddle_actual"][:, 2:4], float)
                        t = np.asarray(h["cur_time"][:, 0], float)
                    pre_vel = np.zeros(2)
                    if e.paired_reset:
                        with h5py.File(e.paired_reset, "r") as h:
                            pre_vel = np.asarray(h["paddle_actual"][-1, 2:4], float)
                    eps.append(dict(src=e.src, dataset=r, split=split, frames=e.frames, first=e.first,
                                    paired=e.paired_reset is not None, actions=e.actions, vel=vel, pre_vel=pre_vel, t=t))
    return eps


def episode_rows(ep):
    """Per-row arrays: paddle (T,2), paddle vel (T,2), puck (T,2), occluded/ghost (T,), actions (T,2)."""
    rows = ep["frames"][ep["first"] + 1:] if ep["paired"] else ep["frames"]
    pad, puck = rows[:, 0:2], rows[:, 3:5]
    bad = (rows[:, 5] > 0.5) | np.all(np.abs(puck - D.GHOST_XY) < D.GHOST_RADIUS, axis=1)
    return pad, ep["vel"], puck, bad, ep["actions"]


def last_hit(pad, puck, bad):
    d = np.linalg.norm(pad - puck, axis=1)
    d[bad] = np.inf
    hits, last = [], -10**9
    for t in J._find_contact_event_centers(d):
        if J._classify_event(t, puck[:, 0], len(d)) == "juggle" and t - last >= J.COOLDOWN_FRAMES:
            hits.append(t)
            last = t
    return hits[-1] if hits else None


# ---------------------------------------------------------------- sim
def make_env():
    from airhockey import AirHockeyEnv
    from sysid.wall_collision.code.wall_restitution_fit import load_clean_sim_config

    cfg = load_clean_sim_config(SIM_CONFIG)
    cfg["max_timesteps"] = 10**9
    env = AirHockeyEnv(copy.deepcopy(cfg))
    env.reset(seed=0)
    return env


class PaddleSim:
    """Sim paddle with the puck turned into a sensor; 2-step action latency outside the sim."""

    def __init__(self):
        self.env = make_env()
        self.sim = self.env.simulator
        self.paddle = self.sim.paddles["paddle_ego"]
        for pk in self.sim.pucks.values():
            for fx in pk.fixtures:
                fx.sensor = True
            pk.position = tuple(self.sim._base_to_box2d_coords(np.array([-0.6, 0.0])))
        self.queue = deque()

    def set_state(self, pos, vel):
        self.paddle.position = tuple(float(v) for v in self.sim._base_to_box2d_coords(np.asarray(pos, float)))
        self.paddle.linearVelocity = tuple(float(v) for v in self.sim._base_to_box2d_coords(np.asarray(vel, float)))
        self.env.current_state["paddles"]["paddle_ego"]["position"] = (float(pos[0]), float(pos[1]))

    def reset(self, pos, vel, queued):
        self.sim.pose_hist.clear()
        self.sim.dpose_hist.clear()
        self.sim.pid_controller.reset()
        self.sim.last_action = np.zeros(2)
        self.queue = deque(np.asarray(a, np.float32).copy() for a in queued)
        self.set_state(pos, vel)

    def step(self, a):
        self.queue.append(np.asarray(a, np.float32).copy())
        self.env.step(self.queue.popleft())
        return self.sim._box2d_to_base_coords(np.array(self.paddle.position, float))


class PuckSim:
    """Sim puck with the paddle turned into a sensor and parked; zero actions."""

    def __init__(self):
        self.env = make_env()
        self.sim = self.env.simulator
        for fx in self.sim.paddles["paddle_ego"].fixtures:
            fx.sensor = True
        self.puck = list(self.sim.pucks.values())[0]

    def rollout(self, pos, vel, n):
        self.puck.position = tuple(float(v) for v in self.sim._base_to_box2d_coords(np.asarray(pos, float)))
        self.puck.linearVelocity = tuple(float(v) for v in self.sim._base_to_box2d_coords(np.asarray(vel, float)))
        self.puck.angularVelocity = 0.0
        out = [np.asarray(pos, float)]
        z = np.zeros(2, np.float32)
        for _ in range(n):
            self.env.step(z)
            out.append(self.sim._box2d_to_base_coords(np.array(self.puck.position, float)))
        return np.asarray(out)


# ---------------------------------------------------------------- paddle experiments
def paddle_episode(ep, horizon=HORIZON, stride=10, warmup=10):
    ps = PaddleSim()
    pad, vel, _, bad, act = episode_rows(ep)
    puck = episode_rows(ep)[2]
    T = len(act)
    off = 0 if ep["paired"] else 1  # unpaired: row 0 is the start state, actions from 1
    # pre-state of action k is row k-1 (or the reset tail for k = 0)
    pre_pos = lambda k: (ep["frames"][ep["first"], 0:2] if (ep["paired"] and k == 0) else pad[k - 1])
    pre_vel = lambda k: (ep["pre_vel"] if (ep["paired"] and k == 0) else vel[k - 1])

    # whole episode, open loop
    ps.reset(pre_pos(off), pre_vel(off), [np.zeros(2)] * LATENCY)
    whole = np.asarray([ps.step(act[k]) for k in range(off, T)])
    whole_err = np.linalg.norm(whole - pad[off:], axis=1)

    def window(t0, H):
        """Sync for `warmup` steps before t0, then H steps open loop from the pre-state of action t0."""
        ws = max(off, t0 - warmup)
        q = [act[k] if k >= off else np.zeros(2) for k in range(ws - LATENCY, ws)]
        ps.reset(pre_pos(ws), pre_vel(ws), q)
        for k in range(ws, t0):
            ps.step(act[k])
            ps.set_state(pad[k], vel[k])
        sim = np.asarray([ps.step(act[k]) for k in range(t0, t0 + H)])
        return sim, pad[t0:t0 + H]

    hz = []
    for t0 in range(off + warmup, T - horizon + 1, stride):
        s, r = window(t0, horizon)
        hz.append(np.linalg.norm(s - r, axis=1))
    lh = last_hit(pad, puck, bad)
    lh_res = None
    if lh is not None and lh + 1 < T and lh >= off:
        H = T - (lh + 1)
        s, r = window(lh + 1, H)  # from the state right after the hit to the last row
        lh_res = dict(t0=int(lh + 1), H=int(H), err=np.linalg.norm(s - r, axis=1).tolist())
    return dict(src=ep["src"], dataset=ep["dataset"], split=ep["split"], T=T,
                whole_err=whole_err.tolist(), whole_sim=whole.tolist(),
                horizon_err=np.asarray(hz).tolist(), last_hit=lh_res)


# ---------------------------------------------------------------- puck experiments
def fit_start(t, xy):
    """p0, v0 at t[0] from a constant-acceleration (sim gravity) least-squares fit; rms (m)."""
    tt = t - t[0]
    y = xy - 0.5 * GRAV[None] * tt[:, None] ** 2
    A = np.c_[np.ones_like(tt), tt]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    rms = float(np.sqrt(((A @ coef - y) ** 2).sum(1).mean()))
    return coef[0], coef[1], rms


def puck_segments(pad, puck, bad, min_len=8, fit_n=4):
    d = np.linalg.norm(pad - puck, axis=1)
    contact = (d < J.CONTACT_THRESH) & ~bad
    T = len(d)
    segs, i = [], 0
    while i < T:
        if contact[i]:
            i += 1
            continue
        j = i
        while j < T and not contact[j]:
            j += 1
        segs.append((i, j - 1))  # contact-free rows [i, j-1]
        i = j
    return [(a, b) for a, b in segs if b - a + 1 >= min_len + fit_n]


def puck_episode(ep, fit_n=4, max_fit_rms=0.01):
    pk = PuckSim()
    pad, _, puck, bad, _ = episode_rows(ep)
    t = ep["t"]
    out = []
    for a, b in puck_segments(pad, puck, bad):
        s = a
        ok = False
        for s in range(a, min(a + 4, b - fit_n)):
            idx = np.arange(s, s + fit_n)
            if bad[idx].any():
                continue
            p0, v0, rms = fit_start(t[idx], puck[idx])
            if rms < max_fit_rms:
                ok = True
                break
        if not ok:
            continue
        te = t[s:b + 1] - t[s]
        n = int(np.ceil(te[-1] / DT)) + 1
        sim = pk.rollout(p0, v0, n)
        ts = np.arange(n + 1) * DT
        simi = np.c_[np.interp(te, ts, sim[:, 0]), np.interp(te, ts, sim[:, 1])]
        real = puck[s:b + 1]
        valid = ~bad[s:b + 1]
        err = np.linalg.norm(simi - real, axis=1)
        side = bool((np.abs(real[valid, 1]) > SIDE_Y - 0.02).any())
        far = bool((real[valid, 0] < -END_X + 0.03).any())
        near = bool((real[valid, 0] > END_X - 0.03).any())
        out.append(dict(src=ep["src"], dataset=ep["dataset"], split=ep["split"], start=int(s), end=int(b),
                        steps=te.tolist(), err=err.tolist(), valid=valid.tolist(), side=side, far_end=far, robot_end=near,
                        fit_rms=rms, v0=np.linalg.norm(v0).item(), sim=simi.tolist()))
    return out


# ---------------------------------------------------------------- summary
def mean_sem(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return None
    return dict(mean=float(v.mean()), sem=float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0, n=int(len(v)), median=float(np.median(v)))


def first_exceed(err, thr=J.CONTACT_THRESH):
    e = np.asarray(err)
    k = np.where(e > thr)[0]
    return int(k[0]) + 1 if len(k) else None


def summarize(P, Q):
    S = {"sim": SIM_CONFIG + f" + {LATENCY}-step action latency", "horizon": HORIZON, "contact_thresh_m": J.CONTACT_THRESH}
    groups = {"all": lambda r: True, "holdout(wsshift)": lambda r: r["split"] == "holdout"}
    for ds in sorted({r["dataset"] for r in P}):
        groups[ds] = (lambda d: (lambda r: r["dataset"] == d))(ds)
    pad = {}
    for g, f in groups.items():
        R = [r for r in P if f(r)]
        hz = np.concatenate([np.asarray(r["horizon_err"]) for r in R if len(r["horizon_err"])], 0)
        whole_rmse = [100 * np.sqrt(np.mean(np.square(r["whole_err"]))) for r in R]
        whole_final = [100 * r["whole_err"][-1] for r in R]
        lh = [r["last_hit"] for r in R if r["last_hit"]]
        pad[g] = dict(
            n_episodes=len(R), n_horizon_starts=int(len(hz)),
            horizon_err_cm={h: mean_sem(100 * hz[:, h - 1]) for h in REPORT_H},
            horizon_within_contact_at_H=float((hz[:, HORIZON - 1] < J.CONTACT_THRESH).mean()),
            horizon_max_err_within_contact=float((hz.max(1) < J.CONTACT_THRESH).mean()),
            whole_episode_rmse_cm=mean_sem(whole_rmse), whole_episode_final_err_cm=mean_sem(whole_final),
            whole_episode_len=mean_sem([r["T"] for r in R]),
            last_hit_windows=dict(n=len(lh), len=mean_sem([w["H"] for w in lh]),
                                  mean_err_cm=mean_sem([100 * np.mean(w["err"]) for w in lh]),
                                  final_err_cm=mean_sem([100 * w["err"][-1] for w in lh]),
                                  max_err_cm=mean_sem([100 * np.max(w["err"]) for w in lh]),
                                  frac_within_contact_whole_window=float(np.mean([np.max(w["err"]) < J.CONTACT_THRESH for w in lh])) if lh else None),
        )
    S["paddle"] = pad
    puck = {}
    kinds = {"all": lambda s: True, "free flight only": lambda s: not (s["side"] or s["far_end"] or s["robot_end"]),
             "side-wall bounce": lambda s: s["side"], "far-end wall": lambda s: s["far_end"], "reaches robot end": lambda s: s["robot_end"]}
    for g, f in kinds.items():
        R = [s for s in Q if f(s)]
        at = {}
        for h in REPORT_H:
            v = [100 * s["err"][h] for s in R if len(s["err"]) > h and s["valid"][h]]
            at[h] = mean_sem(v)
        fe = [first_exceed(np.where(s["valid"], s["err"], 0)) for s in R]
        puck[g] = dict(n_segments=len(R), seg_len=mean_sem([len(s["err"]) - 1 for s in R]),
                       err_cm_at_step=at,
                       frac_within_contact_whole_segment=float(np.mean([x is None for x in fe])) if R else None,
                       steps_until_exceed_contact=mean_sem([x for x in fe if x is not None]))
    hold = [s for s in Q if s["split"] == "holdout"]
    puck["holdout(wsshift) all"] = dict(n_segments=len(hold), err_cm_at_step={h: mean_sem([100 * s["err"][h] for s in hold if len(s["err"]) > h and s["valid"][h]]) for h in REPORT_H})
    S["puck"] = puck
    return S


def run(workers):
    eps = load_episodes()
    os.makedirs(OUT, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        P = list(ex.map(paddle_episode, eps))
        Q = [s for segs in ex.map(puck_episode, eps) for s in segs]
    json.dump(P, open(os.path.join(OUT, "paddle_raw.json"), "w"))
    json.dump(Q, open(os.path.join(OUT, "puck_raw.json"), "w"))
    S = summarize(P, Q)
    json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(json.dumps(S, indent=1))


# ---------------------------------------------------------------- gifs
def _render(real_pad, sim_pad, real_puck, sim_puck, occ, header, cam=None, scale=250):
    import cv2

    W = int(2 * 0.97 * scale)
    Hh = int(0.9 * scale)
    img = np.full((Hh, W, 3), 245, np.uint8)
    px = lambda p: (int(round((p[0] + 0.97) * scale)), int(round((0.45 - p[1]) * scale)))
    cv2.rectangle(img, px((-END_X - 0.0318, SIDE_Y + 0.0318)), px((END_X + 0.0318, -SIDE_Y - 0.0318)), (60, 60, 60), 2)
    cv2.line(img, (W // 2, 0), (W // 2, Hh), (205, 205, 205), 1)
    blue, red = (20, 90, 200), (210, 40, 40)
    ghost = img.copy()
    if sim_pad is not None:
        cv2.circle(ghost, px(sim_pad), int(J.PADDLE_RADIUS * scale), blue, -1, cv2.LINE_AA)
    if sim_puck is not None:
        cv2.circle(ghost, px(sim_puck), int(J.PUCK_RADIUS * scale), red, -1, cv2.LINE_AA)
    cv2.addWeighted(ghost, 0.3, img, 0.7, 0, dst=img)
    if sim_pad is not None:
        cv2.circle(img, px(sim_pad), int(J.PADDLE_RADIUS * scale), blue, 1, cv2.LINE_AA)
    if sim_puck is not None:
        cv2.circle(img, px(sim_puck), int(J.PUCK_RADIUS * scale), red, 1, cv2.LINE_AA)
    if real_pad is not None:
        cv2.circle(img, px(real_pad), int(J.PADDLE_RADIUS * scale), blue, -1, cv2.LINE_AA)
    if real_puck is not None:
        cv2.circle(img, px(real_puck), int(J.PUCK_RADIUS * scale), red, 2 if occ else -1, cv2.LINE_AA)
    cv2.putText(img, "robot", (W - 52, Hh // 2 + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 120, 120), 1, cv2.LINE_AA)
    head = np.full((58, W, 3), 255, np.uint8)
    for i, line in enumerate(header):
        cv2.putText(head, line[:70], (6, 17 + 19 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    parts = [head]
    if cam is not None:
        c = cv2.cvtColor(cam, cv2.COLOR_BGR2RGB)
        parts.append(cv2.resize(c, (W, int(W * c.shape[0] / c.shape[1]))))
    parts.append(img)
    return np.concatenate(parts, 0)


def _cam(src, rows):
    with h5py.File(src, "r") as h:
        return np.asarray(h["train_img"][rows[0]:rows[-1] + 1])


def paddle_lasthit_gif(r, ep, path, title):
    """Last-hit -> end window of one episode: real paddle/puck solid, sim paddle (logged actions, open loop) ghost."""
    import imageio.v2 as imageio

    pad, vel, puck, bad, act = episode_rows(ep)
    t0, H = r["last_hit"]["t0"], r["last_hit"]["H"]
    ps = PaddleSim()
    off = 0 if ep["paired"] else 1
    ws = max(off, t0 - 10)
    pre_pos = ep["frames"][ep["first"], 0:2] if (ep["paired"] and ws == 0) else pad[ws - 1]
    pre_v = ep["pre_vel"] if (ep["paired"] and ws == 0) else vel[ws - 1]
    ps.reset(pre_pos, pre_v, [act[k] if k >= off else np.zeros(2) for k in range(ws - LATENCY, ws)])
    for k in range(ws, t0):
        ps.step(act[k]); ps.set_state(pad[k], vel[k])
    sim = [ps.step(act[k]) for k in range(t0, t0 + H)]
    rows = list(range(t0, t0 + H))
    cams = _cam(r["src"], rows)
    frames = []
    for i, k in enumerate(rows):
        e = 100 * np.linalg.norm(sim[i] - pad[k])
        frames.append(_render(pad[k], sim[i], puck[k], None, bad[k],
                              [title,
                               f"step {i + 1}/{H} ({(i + 1) * DT:.2f} s)   paddle err {e:4.1f} cm   (solid real, ghost sim)",
                               r["src"].split("data/")[1][:68]], cams[i]))
    frames += [frames[-1]] * 20
    imageio.mimsave(path, frames, duration=50, loop=0)  # ms per frame (20 fps, real time)
    return H


def _all_one(args):
    r, ep, path = args
    paddle_lasthit_gif(r, ep, path, f"PADDLE: last hit -> episode end, mean err {100 * np.mean(r['last_hit']['err']):.1f} cm")
    return path


def all_paddle_gifs(workers):
    """One last-hit -> end paddle GIF per real episode that has a successful hit."""
    P = json.load(open(os.path.join(OUT, "paddle_raw.json")))
    eps = {e["src"]: e for e in load_episodes()}
    gdir = os.path.join(OUT, "gifs_paddle_all")
    os.makedirs(gdir, exist_ok=True)
    jobs, index, skipped = [], [], []
    for r in P:
        if not r["last_hit"]:
            skipped.append(r["src"]); continue
        rel = r["src"].split("data/")[1]
        name = rel.replace("/episode_hdf5/", "__").replace("/", "__").replace(".hdf5", "").replace(">", "gt") + ".gif"
        path = os.path.join(gdir, name)
        jobs.append((r, eps[r["src"]], path))
        index.append(dict(gif=path, src=r["src"], dataset=r["dataset"], H=r["last_hit"]["H"],
                          mean_err_cm=100 * float(np.mean(r["last_hit"]["err"])),
                          final_err_cm=100 * float(r["last_hit"]["err"][-1]), max_err_cm=100 * float(np.max(r["last_hit"]["err"]))))
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(_all_one, jobs))
    json.dump(dict(gifs=index, no_hit=skipped), open(os.path.join(gdir, "index.json"), "w"), indent=1)
    print(f"{len(index)} gifs in {gdir}; {len(skipped)} episodes without a successful hit skipped")


def gifs():
    import imageio.v2 as imageio

    P = json.load(open(os.path.join(OUT, "paddle_raw.json")))
    Q = json.load(open(os.path.join(OUT, "puck_raw.json")))
    eps = {e["src"]: e for e in load_episodes()}
    gdir = os.path.join(OUT, "gifs")
    os.makedirs(gdir, exist_ok=True)
    made = []
    # paddle: last-hit -> end windows, picked at the 10th / 50th / 90th percentile of mean error
    L = [(np.mean(r["last_hit"]["err"]), r) for r in P if r["last_hit"] and r["last_hit"]["H"] >= 20]
    L.sort(key=lambda x: x[0])
    for tag, q in (("good", 0.1), ("typical", 0.5), ("bad", 0.9)):
        m, r = L[int(q * (len(L) - 1))]
        p = os.path.join(gdir, f"paddle_{tag}_lasthit_window.gif")
        H = paddle_lasthit_gif(r, eps[r["src"]], p, f"PADDLE ({tag}): last hit -> episode end, sim open loop from the hit")
        made.append(dict(gif=p, mean_err_cm=100 * m, H=H, src=r["src"]))
    # puck: segments >= 30 steps, picked by mean error percentile
    S = [(np.mean(np.asarray(s["err"])[np.asarray(s["valid"])]), s) for s in Q if len(s["err"]) >= 30]
    S.sort(key=lambda x: x[0])
    for tag, q in (("good", 0.1), ("typical", 0.5), ("bad", 0.9)):
        m, s = S[int(q * (len(S) - 1))]
        ep = eps[s["src"]]
        pad, vel, puck, bad, act = episode_rows(ep)
        rows = list(range(s["start"], s["end"] + 1))
        cams = _cam(s["src"], rows)
        kind = ", ".join(k for k in ("side", "far_end", "robot_end") if s[k]) or "free flight"
        frames = []
        for i, k in enumerate(rows):
            e = 100 * s["err"][i]
            frames.append(_render(None, None, puck[k], s["sim"][i], bad[k],
                                  [f"PUCK ({tag}): contact-free segment, sim from real start state [{kind}]",
                                   f"step {i}/{len(rows) - 1} ({s['steps'][i]:.2f} s)   puck err {e:5.1f} cm   (solid real, ghost sim)",
                                   s["src"].split("data/")[1][:68]], cams[i]))
        frames += [frames[-1]] * 20
        p = os.path.join(gdir, f"puck_{tag}_segment.gif")
        imageio.mimsave(p, frames, duration=50, loop=0)
        made.append(dict(gif=p, mean_err_cm=100 * m, n=len(rows), kind=kind, src=s["src"]))
    json.dump(made, open(os.path.join(gdir, "index.json"), "w"), indent=1)
    print(json.dumps(made, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--gifs", action="store_true")
    ap.add_argument("--all-paddle-gifs", action="store_true")
    ap.add_argument("--workers", type=int, default=48)
    a = ap.parse_args()
    if a.run:
        run(a.workers)
    if a.gifs:
        gifs()
    if a.all_paddle_gifs:
        all_paddle_gifs(a.workers)
