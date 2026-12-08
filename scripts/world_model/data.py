"""Real-robot transitions for the MLP world model.

The input state is the 432-dim actor input of the best new-sim policy
(``latest_models/ceiling/newsim_scratch_cap7000_swa``, ``rma_mode: history_privileged``):

    [  0: 15]  paddle history, frames t-4 .. t: [x, y, occ] (oldest first)
    [ 15: 30]  puck history,   frames t-4 .. t: [x, y, occ]
    [ 30:430]  50-step window, steps t-50 .. t-1: [paddle x, y, occ, puck x, y, occ, a]
    [430:432]  last action a_{t-1}

(the actor's flat ``policy_obs`` order, ``HistoryActor.split_policy_obs``)

plus the current action a_t (434 inputs). Target = paddle (x, y) and puck (x, y) at t+1.

Logging convention (scripts/td3/helper/real_policy_runner.py): each episode-HDF5 row is
written *after* ``env.step``, so row k holds the state reached by executing ``policy_action[k]``.
The state the policy saw when choosing a_k is row k-1, or, for k = 0, the last row of the reset
recording that immediately precedes the episode (paired by timestamp). Frames are in the policy's
observation frame: paddle = ``pose[:, :2]`` (= ``paddle_actual`` + center/paddle offsets),
puck = ``puck[:, :2]`` with ``puck[:, 2]`` the occluded flag (1 = occluded). The paddle flag is 0
on the real robot.

Episode-start padding matches deployment: the window is the first frame repeated with zero
actions (``StepHistoryBuffer.reset``); the 5-frame obs uses the real reset frames before the
episode; the last action at k = 0 is 0 (not logged). Without a paired reset recording, row 0 is
used as the seed frame (obs padded by repeating it) and the episode yields T - 1 transitions.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field

import h5py
import numpy as np

DATA = "data"
TRAIN_ROOTS = [
    "td3_online_real_finetune",
    "sysid_v2_real_workspace_original_hist4_ckpt1975000_newest_frame_maxr12_no_estop_count",
    "eval_new_sim_T10000",
    "evaluate_newsim_cap7000_recycle_seed0_trial3_ep5",
]
HOLDOUT_ROOTS = ["eval_new_sim_T10000_wsshift"]

OBS_FRAMES = 5
HIST = 50
FRAME = 6  # paddle x, y, occ, puck x, y, occ
STATE_DIM = OBS_FRAMES * FRAME + 2 + HIST * (FRAME + 2)  # 432
IN_DIM = STATE_DIM + 2  # 434
OUT_DIM = 4  # paddle x, y, puck x, y
RESET_PAIR_MAX_GAP_S = 0.15
# Detector false positive: when the puck is lost near the far end, the detector reports a fixed
# point near the robot-end wall, flagged visible. Targets there (and any one-step puck jump > 0.5 m,
# i.e. > 10 m/s) are masked like occluded targets; inputs are left as logged (the policy saw them).
GHOST_XY = np.array([0.894, -0.293])
GHOST_RADIUS = 0.012
MAX_PUCK_STEP = 0.5


@dataclass
class Episode:
    src: str
    frames: np.ndarray  # (S + T, 6) seed frames then one frame per row
    actions: np.ndarray  # (T, 2) action of row k, executed from frame s + k - 1 ... see first
    first: int  # index into frames of X_0 (state the first action was chosen from)
    paired_reset: str | None
    times: np.ndarray = field(default=None)

    @property
    def n_transitions(self) -> int:
        return len(self.actions) - self.action_offset

    @property
    def action_offset(self) -> int:
        # With a paired reset, action k goes from frame first+k to first+k+1 for k = 0..T-1.
        # Without one, frames[first] is row 0 itself, so action 0 has no logged pre-state.
        return 0 if self.paired_reset else 1


def _frames(h) -> np.ndarray:
    pose = np.asarray(h["pose"][:, :2], np.float64)
    puck = np.asarray(h["puck"][:, :3], np.float64)
    return np.concatenate([pose, np.zeros((len(pose), 1)), puck], axis=1)


def _episode_files(run_dir: str) -> list[str]:
    fs = glob.glob(os.path.join(run_dir, "episode_hdf5", "**", "trajectory_data*.hdf5"), recursive=True)
    return sorted(f for f in fs if "/estop/" not in f)  # estop/ files are byte copies of other buckets


def load_run(run_dir: str) -> list[Episode]:
    resets = []
    for f in glob.glob(os.path.join(run_dir, "reset_hdf5", "**", "*.hdf5"), recursive=True):
        with h5py.File(f, "r") as h:
            resets.append((float(h["cur_time"][-1, 0]), f))
    eps = []
    for f in _episode_files(run_dir):
        with h5py.File(f, "r") as h:
            if "policy_action" not in h:
                continue
            fr = _frames(h)
            act = np.asarray(h["policy_action"][:, :2], np.float64)
            t = np.asarray(h["cur_time"][:, 0], np.float64)
        if len(act) < 2:
            continue
        best = None
        for t_end, rf in resets:
            gap = t[0] - t_end
            if 0.0 <= gap <= RESET_PAIR_MAX_GAP_S and (best is None or gap < best[0]):
                best = (gap, rf)
        if best is not None:
            with h5py.File(best[1], "r") as h:
                rfr = _frames(h)[-(OBS_FRAMES):]
            frames = np.concatenate([rfr, fr], axis=0)
            eps.append(Episode(f, frames, act, first=len(rfr) - 1, paired_reset=best[1], times=t))
        else:
            eps.append(Episode(f, fr, act, first=0, paired_reset=None, times=t))
    return eps


def load_roots(roots: list[str]) -> list[Episode]:
    out = []
    for r in roots:
        runs = sorted({f.split("/episode_hdf5/")[0] for f in glob.glob(f"{DATA}/{r}/**/episode_hdf5/**/*.hdf5", recursive=True)})
        for run in runs:
            out.extend(load_run(run))
    return out


def split_state(s):
    """(obs30, window (.., 50, 8), prev_action) views of a (.., 432[+]) state array."""
    return s[..., :30], s[..., 30:430].reshape(*s.shape[:-1], HIST, FRAME + 2), s[..., 430:432]


class StateBuilder:
    """Rolling 432-dim actor state, updated exactly like the deployed HistoryAgent."""

    def __init__(self, seed_frames: np.ndarray):
        # seed_frames: (n, 6), the frames up to and including X_0 (n >= 1)
        sf = np.asarray(seed_frames, np.float64)
        if len(sf) < OBS_FRAMES:
            sf = np.concatenate([np.repeat(sf[:1], OBS_FRAMES - len(sf), axis=0), sf], axis=0)
        self.obs = sf[-OBS_FRAMES:].copy()  # (5, 6) oldest -> newest
        self.last_action = np.zeros(2)
        self.window = np.zeros((HIST, FRAME + 2))
        self.window[:, :FRAME] = self.obs[-1]

    def state(self) -> np.ndarray:
        return np.concatenate([self.obs[:, :3].reshape(-1), self.obs[:, 3:].reshape(-1), self.window.reshape(-1), self.last_action])

    def step(self, action: np.ndarray, next_frame: np.ndarray) -> None:
        # HistoryAgent.act pushes (x_t, a_t) after acting; the env then appends the new frame.
        self.window[:-1] = self.window[1:]
        self.window[-1, :FRAME] = self.obs[-1]
        self.window[-1, FRAME:] = action
        self.obs[:-1] = self.obs[1:]
        self.obs[-1] = next_frame
        self.last_action = np.asarray(action, np.float64).copy()


def episode_arrays(ep: Episode):
    """(X, Y, cur, mask): inputs (N, 434), next positions (N, 4), current positions (N, 4),
    target mask (N, 4) (puck terms 0 where the puck is occluded, a ghost detection, or jumps
    > 0.5 m at t+1)."""
    sb = StateBuilder(ep.frames[: ep.first + 1])
    X, Y, C, M = [], [], [], []
    off = ep.action_offset
    for k in range(off, len(ep.actions)):
        i = ep.first + (k - off)  # frame index of the state a_k is chosen from
        a = ep.actions[k]
        nxt = ep.frames[i + 1]
        cur = sb.obs[-1]
        X.append(np.concatenate([sb.state(), a]))
        Y.append(nxt[[0, 1, 3, 4]])
        C.append(cur[[0, 1, 3, 4]])
        occ = (
            nxt[5] > 0.5
            or np.all(np.abs(nxt[3:5] - GHOST_XY) < GHOST_RADIUS)
            or np.linalg.norm(nxt[3:5] - cur[3:5]) > MAX_PUCK_STEP
        )
        M.append([1.0, 1.0, 0.0 if occ else 1.0, 0.0 if occ else 1.0])
        sb.step(a, nxt)
    return (np.asarray(X, np.float32), np.asarray(Y, np.float32), np.asarray(C, np.float32), np.asarray(M, np.float32))


def build(eps: list[Episode]):
    parts = [episode_arrays(e) for e in eps]
    ep_id = np.concatenate([np.full(len(p[0]), i) for i, p in enumerate(parts)])
    X, Y, C, M = (np.concatenate([p[j] for p in parts]) for j in range(4))
    return X, Y, C, M, ep_id


def balanced_folds(lengths: list[int], k: int = 5, seed: int = 0) -> np.ndarray:
    """Assign episodes to k folds, greedily balancing transition counts (largest first)."""
    rng = np.random.default_rng(seed)
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], rng.random()))
    tot = np.zeros(k)
    fold = np.zeros(len(lengths), int)
    for i in order:
        j = int(np.argmin(tot))
        fold[i] = j
        tot[j] += lengths[i]
    return fold
