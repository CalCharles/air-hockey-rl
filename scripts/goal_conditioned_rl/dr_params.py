"""Domain-randomization parameter sets for the CRL + context-encoder precursor (context-encoder spec section 11.1).

Ten physics parameters, +-25 % around the all4 sim (configs/new_juggle/sysid_v2_hist4_realplant.yaml with the all4
sim overrides; the overrides only touch hist_len / puck_noise, so the centres are the realplant sysid values):

    paddle_density, puck_damping, gravity, side_wall_restitution, end_wall_restitution, puck_restitution,
    pid_kp, pid_ki, paddle_damping, puck_density

Wall restitutions are capped at 1.0 (as configs/new_juggle/tasks_v2/sim_drfull_juggle.yaml does), so the side wall
range is [0.675, 1.0]. pid_kd (0 in the sim) and force_scaling (0.99, cannot go +25 %) are not randomized.

Two coordinates are used:
  * box coordinate  u in [-1, 1]^10 : position inside the training box (lo -> -1, hi -> +1). Holdout distances.
  * relative coordinate r = (v / centre - 1) / 0.25 : the oracle context input. Equal to u except on the capped
    side wall; OOD sets have |r| > 1.

Sets (all generated from fixed seeds, identical across arms and run seeds):
  * test_id  : 64 Sobol points inside the box (final in-distribution evaluation)
  * val_id   : 16 Sobol points inside the box (during-training evaluation / best-checkpoint selection)
  * training : uniform in the box, rejecting any sample within box-L2 radius ``r_excl`` of a test or val point;
               r_excl is chosen so that ``excluded_fraction`` (15 %) of the box is excluded.
  * ood_all  : 64 sets, every parameter's deviation |r| ~ U[1.2, 2.0] (30-50 %) with a random sign; a sign whose
               value is infeasible (wall restitution > 1) is flipped.
  * ood_axis : single-parameter sets at +-40 % (others at the centre); infeasible ones skipped (side wall +).
  * nominal  : the centre.
"""

from __future__ import annotations

import json

import numpy as np
from scipy.stats import qmc

PARAMS = ("paddle_density", "puck_damping", "gravity", "side_wall_restitution", "end_wall_restitution",
          "puck_restitution", "pid_kp", "pid_ki", "paddle_damping", "puck_density")
RESTITUTION_CAP = {"side_wall_restitution": 1.0, "end_wall_restitution": 1.0}
SCALE = 0.25


class DRSpace:
    def __init__(self, sim_params: dict, scale: float = SCALE, n_test: int = 64, n_val: int = 16, n_ood: int = 64,
                 excluded_fraction: float = 0.15, set_seed: int = 20261129, ranges: dict | None = None,
                 feasible_fn=None, extra_holdout=None):
        """ranges: optional {param: [lo, hi]} replacing the +-scale box for those parameters (feasible-range DR).
        With ranges given, the OOD sets are built relative to the box (see _ood_box) and, if feasible_fn
        (list of param dicts -> bool array) is given, kept only where physically feasible.
        extra_holdout: optional [n, 10] parameter values (e.g. adaptation targets inside the box) that training
        must also avoid: added to the holdout points before the exclusion radius is chosen. test / val sets are
        unchanged by it."""
        self.names = PARAMS
        self.centre = np.array([float(sim_params[k]) for k in PARAMS])
        self.scale = scale
        a, b = self.centre * (1 - scale), self.centre * (1 + scale)
        lo, hi = np.minimum(a, b), np.maximum(a, b)  # gravity is negative
        for i, k in enumerate(PARAMS):
            if k in RESTITUTION_CAP:
                hi[i] = min(hi[i], RESTITUTION_CAP[k])
        self.custom = bool(ranges)
        for k, (a_, b_) in (ranges or {}).items():
            i = PARAMS.index(k)
            lo[i], hi[i] = float(min(a_, b_)), float(max(a_, b_))
        self.lo, self.hi = lo, hi
        self.dim = len(PARAMS)
        self.feasible_fn = feasible_fn
        rng = np.random.default_rng(set_seed)
        n_pow2 = 1 << int(np.ceil(np.log2(n_test + n_val)))
        sob = qmc.Sobol(self.dim, scramble=True, seed=set_seed).random(n_pow2)[:n_test + n_val]
        u = 2 * sob - 1
        self.test_u, self.val_u = u[:n_test], u[n_test:]
        self.holdout_u = u
        if extra_holdout is not None and len(extra_holdout):
            self.holdout_u = np.concatenate([u, self.to_u(np.atleast_2d(np.asarray(extra_holdout, float)))])
        self.r_excl = self._exclusion_radius(excluded_fraction, rng)
        if self.custom:
            self.ood_all = self._ood_box(n_ood, rng)
            self.ood_axis, self.ood_axis_names = self._ood_box_axis(1.6)
        else:
            self.ood_all = self._ood_all(n_ood, rng)
            self.ood_axis, self.ood_axis_names = self._ood_axis(0.40)
        self.targets, self.target_names = np.zeros((0, self.dim)), []

    # ------------------------------------------------------------------------------------------- coordinates
    def from_u(self, u):
        return self.lo + (np.asarray(u) + 1) / 2 * (self.hi - self.lo)

    def to_u(self, v):
        return 2 * (np.asarray(v) - self.lo) / (self.hi - self.lo) - 1

    def rel(self, v):
        """Oracle context: relative deviation from the centre in units of the DR scale."""
        return ((np.asarray(v) / self.centre) - 1) / self.scale

    def _min_holdout_dist(self, u):
        d = np.linalg.norm(u[:, None, :] - self.holdout_u[None], axis=-1)
        return d.min(1)

    def _exclusion_radius(self, frac, rng):
        d = np.sort(self._min_holdout_dist(rng.uniform(-1, 1, (200_000, self.dim))))
        return float(d[int(frac * len(d))])

    # ------------------------------------------------------------------------------------------------- sets
    def sample_train(self, rng, n):
        out = np.zeros((0, self.dim))
        while len(out) < n:
            u = rng.uniform(-1, 1, (4 * n, self.dim))
            out = np.concatenate([out, u[self._min_holdout_dist(u) > self.r_excl]])
        return self.from_u(out[:n])

    def _ood_all(self, n, rng):
        mag = rng.uniform(1.2, 2.0, (n, self.dim)) * self.scale
        sign = rng.choice([-1.0, 1.0], (n, self.dim))
        v = self.centre * (1 + sign * mag)  # relative deviation; for gravity +1 = stronger pull
        for i, k in enumerate(PARAMS):
            if k in RESTITUTION_CAP:
                bad = v[:, i] > RESTITUTION_CAP[k]
                v[bad, i] = self.centre[i] * (1 - mag[bad, i])
        return v

    def _ood_axis(self, dev):
        sets, names = [], []
        for i, k in enumerate(PARAMS):
            for s in (-1, 1):
                v = self.centre.copy()
                v[i] = self.centre[i] * (1 + s * dev)
                if k in RESTITUTION_CAP and v[i] > RESTITUTION_CAP[k]:
                    continue
                sets.append(v)
                names.append(f"{k}{'+' if s > 0 else '-'}{int(dev * 100)}")
        return np.array(sets), names

    def _feasible(self, values):
        if self.feasible_fn is None:
            return np.ones(len(values), bool)
        return np.asarray(self.feasible_fn(self.as_dicts(values)), bool)

    def _clip_phys(self, v):
        for i, k in enumerate(PARAMS):
            if k in RESTITUTION_CAP:
                v[..., i] = np.minimum(v[..., i], RESTITUTION_CAP[k])
        return v

    def _ood_box(self, n, rng):
        """Every parameter outside the box by 20-100 % of its half-width, random side; physically feasible only."""
        mid, half = (self.lo + self.hi) / 2, (self.hi - self.lo) / 2
        out = np.zeros((0, self.dim))
        for _ in range(50):
            m = 4 * n
            v = mid + rng.choice([-1.0, 1.0], (m, self.dim)) * half * rng.uniform(1.2, 2.0, (m, self.dim))
            v = self._clip_phys(v)
            outside = np.all((v < self.lo - 1e-9) | (v > self.hi + 1e-9) | (half < 1e-12), axis=1)
            v = v[outside]
            v = v[self._feasible(v)] if len(v) else v
            out = np.concatenate([out, v])
            if len(out) >= n:
                break
        return out[:n]

    def _ood_box_axis(self, k_half):
        mid, half = (self.lo + self.hi) / 2, (self.hi - self.lo) / 2
        sets, names = [], []
        base = np.clip(self.centre, self.lo, self.hi)
        for i, k in enumerate(PARAMS):
            if half[i] < 1e-12:  # parameter fixed (not randomized): no axis set
                continue
            for s in (-1, 1):
                v = base.copy()
                v[i] = mid[i] + s * k_half * half[i]
                if k in RESTITUTION_CAP and v[i] > RESTITUTION_CAP[k]:
                    continue
                sets.append(v)
                names.append(f"{k}{'+' if s > 0 else '-'}{k_half:g}hw")
        sets = np.array(sets)
        ok = self._feasible(sets)
        return sets[ok], [n_ for n_, o in zip(names, ok) if o]

    def set_targets(self, named: dict):
        """Extra eval group: {name: {param: value}}, unspecified parameters at the centre."""
        rows, names = [], []
        for nm, d in named.items():
            v = self.centre.copy()
            for k, x in d.items():
                v[PARAMS.index(k)] = float(x)
            rows.append(v)
            names.append(nm)
        self.targets, self.target_names = np.array(rows).reshape(-1, self.dim), names

    def eval_sets(self):
        """name -> [n, 10] parameter values."""
        out = dict(test_id=self.from_u(self.test_u), val_id=self.from_u(self.val_u), ood_all=self.ood_all,
                   ood_axis=self.ood_axis, nominal=self.centre[None])
        if len(self.targets):
            out["targets"] = self.targets
        return out

    def as_dicts(self, values):
        return [{k: float(x) for k, x in zip(PARAMS, row)} for row in np.atleast_2d(values)]

    def summary(self) -> dict:
        return dict(params=list(PARAMS), centre=self.centre.tolist(), lo=self.lo.tolist(), hi=self.hi.tolist(),
                    r_excl=self.r_excl, ood_axis_names=self.ood_axis_names, target_names=self.target_names,
                    sets={k: v.tolist() for k, v in self.eval_sets().items()})

    def dump(self, path):
        with open(path, "w") as f:
            json.dump(self.summary(), f, indent=1)
