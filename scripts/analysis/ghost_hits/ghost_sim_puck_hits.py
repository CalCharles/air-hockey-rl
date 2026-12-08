"""Would the ghost (sim paddle replaying logged actions) have hit the puck? Swap in a colliding sim puck
`lead` steps before the first ghost contact and apply the juggle-counter hit test to the sim puck.
Control: same procedure with the paddle forced onto the real paddle track, on real known hits / known misses."""
import json, os, sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
from scripts.analysis import sim_vs_real_isolated as S
from scripts.analysis.last_hit_to_end import hit_frames
from scripts.td3.helper import juggle_counter as J
from three_datasets import D

TH, EXTRA = J.CONTACT_THRESH, 30
BOTTOM_X = 0.9652 - (0.03175 + 0.03)  # puck_hit_bottom termination line (table_x_bot - puck_radius - boundary), obs frame

def fit_state(ep, puck, bad, s, n=6, max_rms=0.03):
    """Real puck position / velocity at row s from a sim-gravity constant-acceleration fit to the valid rows in
    [s-n+1, s], keeping only rows after the last side-wall bounce (y-direction flip)."""
    rows = [k for k in range(max(0, s - n + 1), s + 1) if not bad[k]]
    if len(rows) < 3 or rows[-1] != s: return None
    dy = np.diff(puck[rows, 1])
    flips = [i + 1 for i in range(1, len(dy)) if np.sign(dy[i]) != np.sign(dy[i - 1]) and abs(dy[i]) > 0.01 and abs(dy[i - 1]) > 0.01]
    if flips: rows = rows[flips[-1]:]
    if len(rows) < 3: return None
    t = ep["t"][rows]
    p0, v0, rms = S.fit_start(t, puck[rows])
    if rms > max_rms: return None
    dt = ep["t"][s] - t[0]
    return p0 + v0 * dt + 0.5 * S.GRAV * dt ** 2, v0 + S.GRAV * dt

def simulate(ep, start, spawn, end, force_real):
    """Rows start..end-1: paddle from logged actions (synced 10 steps before start), sim puck placed at real row `spawn`."""
    pad, vel, puck, bad, act = S.episode_rows(ep)
    T = len(act); off = 0 if ep["paired"] else 1
    st = fit_state(ep, puck, bad, spawn)
    if st is None: return None
    ps = S.PaddleSim(); sim = ps.sim; pk = list(sim.pucks.values())[0]
    ws = max(off, start - 10)
    pp = ep["frames"][ep["first"], 0:2] if (ep["paired"] and ws == 0) else pad[ws - 1]
    pv = ep["pre_vel"] if (ep["paired"] and ws == 0) else vel[ws - 1]
    ps.reset(pp, pv, [act[k] if k >= off else np.zeros(2) for k in range(ws - S.LATENCY, ws)])
    for k in range(ws, start):
        ps.step(act[k]); ps.set_state(pad[k], vel[k])
    P, Q = [], []
    for k in range(start, end):
        p = ps.step(act[k] if k < T else np.zeros(2, np.float32))
        if force_real and k < T:
            ps.set_state(pad[k], vel[k]); p = pad[k]
        if k == spawn:
            for fx in pk.fixtures: fx.sensor = False
            pk.position = tuple(float(v) for v in sim._base_to_box2d_coords(np.asarray(st[0], float)))
            pk.linearVelocity = tuple(float(v) for v in sim._base_to_box2d_coords(np.asarray(st[1], float)))
            pk.angularVelocity = 0.0; pk.awake = True
        P.append(np.asarray(p, float))
        Q.append(sim._box2d_to_base_coords(np.array(pk.position, float)) if k >= spawn else puck[k])
    return np.asarray(P), np.asarray(Q)

def judge(ep, start, spawn, P, Q):
    """Juggle-counter hit test on the sim puck after the swap. Global-index arrays so the 25-frame pre-window uses real puck x."""
    _, _, puck, bad, _ = S.episode_rows(ep)
    below = np.where(Q[spawn - start:, 0] >= BOTTOM_X)[0]
    term = spawn + int(below[0]) if len(below) else None  # sim episode ends here (puck hit bottom)
    if term is not None:
        P, Q = P[:term - start + 1], Q[:term - start + 1]
    n = start + len(P)
    x = np.r_[puck[:start, 0], Q[:, 0]]
    d = np.full(n, np.inf)
    d[spawn:] = np.linalg.norm(P[spawn - start:] - Q[spawn - start:], axis=1)
    hits, last, evs = [], -10**9, []
    for t in J._find_contact_event_centers(d):
        c = J._classify_event(t, x, n); evs.append((int(t - spawn), c))
        if c == "juggle" and t - last >= J.COOLDOWN_FRAMES: hits.append(int(t - spawn)); last = t
    wall = bool(np.any(Q[spawn - start:, 0] > S.END_X - 0.003))
    return dict(hit=bool(hits), hits=hits, events=evs, contact=bool(evs), end_wall=wall, terminated=None if term is None else int(term - spawn),
                max_up=float(Q[spawn - start, 0] - Q[spawn - start:, 0].min()))

def entries(d, bad, frm):
    """Rows where the distance enters the contact zone (after first separation from `frm`)."""
    dd = d.copy(); dd[bad] = np.inf
    sep = frm + int(np.argmax(dd[frm:] >= TH)) if np.any(dd[frm:] >= TH) else len(d)
    out, inside = [], False
    for i in range(sep, len(d)):
        if dd[i] < TH and not inside: out.append(i); inside = True
        elif dd[i] >= TH and np.isfinite(dd[i]): inside = False
    return out

def spawn_row(bad, entry, lead, lo):
    for s in range(entry - lead, max(lo, entry - lead - 4) - 1, -1):
        if s >= lo and not bad[s]: return s
    return None

def ghost_job(args):
    r, ep, lead = args
    pad, vel, puck, bad, act = S.episode_rows(ep)
    t0, H = r["last_hit"]["t0"], r["last_hit"]["H"]
    T = len(act)
    out = dict(src=r["src"], dataset=r["dataset"], lead=lead)
    for mode in ("ghost", "real"):
        if mode == "ghost":

            import ghost_hits as G
            P0 = G.sim_window(r, ep)[0]
        else:
            P0 = pad[t0:t0 + H]
        d = np.full(T, np.inf); d[t0:t0 + H] = np.linalg.norm(P0 - puck[t0:t0 + H], axis=1)
        e = entries(d, bad, t0)
        if not e: out[mode] = dict(status="no_contact", hit=False); continue
        s = spawn_row(bad, e[0], lead, t0 + 1)
        res = simulate(ep, t0, s, T + EXTRA, mode == "real") if s is not None else None
        if res is None: out[mode] = dict(status="no_start_state", hit=None, entry=int(e[0] - t0)); continue
        res_d = np.linalg.norm(res[0] - res[1], axis=1)[s - t0:]
        out[mode] = dict(status="ok", entry=int(e[0] - t0), spawn=int(s - t0), H=int(H), real_min_d=float(np.nanmin(np.where(bad[t0:t0+H], np.inf, d[t0:t0+H])[e[0]-t0:])), sim_min_d=float(res_d.min()), **judge(ep, t0, s, *res))
    return out

def control_job(args):
    """Real paddle forced, real known hits (from hit_frames on the full episode): does the sim say 'hit'?"""
    ep, h, lead = args
    pad, vel, puck, bad, act = S.episode_rows(ep)
    d = np.linalg.norm(pad - puck, axis=1); d[bad] = np.inf
    i = h
    while i > 0 and d[i - 1] < TH: i -= 1
    s = spawn_row(bad, i, lead, 1)
    if s is None or s - 15 < 1: return None
    res = simulate(ep, s - 5, s, min(len(act), h + 40), True)
    if res is None: return None
    j = judge(ep, s - 5, s, *res)
    return dict(src=ep["src"], h=int(h), **j)

def mean_sem(b):
    b = np.asarray(b, float); return 100 * b.mean(), 100 * b.std(ddof=1) / np.sqrt(len(b))

if __name__ == "__main__":
    OUTD = os.path.join(S.OUT, "gifs_paddle_3datasets")
    P = [r for r in json.load(open(os.path.join(S.OUT, "paddle_raw.json"))) if r["dataset"] in D and r["last_hit"]]
    eps = {e["src"]: e for e in S.load_episodes()}
    with ProcessPoolExecutor(32) as ex:
        R = {lead: list(ex.map(ghost_job, [(r, eps[r["src"]], lead) for r in P])) for lead in (3, 2, 5)}
        cj = []
        for r in P:
            ep = eps[r["src"]]; pad, _, puck, bad, _ = S.episode_rows(ep)
            cj += [(ep, h, 3) for h in hit_frames(pad, puck, bad) if h > 30 and h + 30 < len(pad)]
        C = [c for c in ex.map(control_job, cj) if c is not None]
    json.dump(dict(ghost=R, control_known_hits=C), open(os.path.join(OUTD, "ghost_sim_puck_hits.json"), "w"), indent=1)
    for lead, rows in R.items():
        print(f"--- lead {lead} steps")
        for mode in ("ghost", "real"):
            for name, sel in [("ALL3", lambda x: True)] + [(d[:14], lambda x, d=d: x["dataset"] == d) for d in D]:
                k = [x[mode] for x in rows if sel(x)]
                st = {s: sum(y["status"] == s for y in k) for s in ("ok", "no_contact", "no_start_state")}
                hits = sum(bool(y.get("hit")) for y in k); contact = sum(bool(y.get("contact")) for y in k)
                wall = sum(bool(y.get("hit")) and y.get("end_wall") for y in k)
                print(f"{mode:5s} {name:14s} n={len(k)} hit {hits} ({100*hits/len(k):.1f}%) | simulated {st['ok']} contact-in-sim {contact} no-contact {st['no_contact']} no-start {st['no_start_state']} | hits w/ end-wall touch {wall}")
    hm = [c["hit"] for c in C]
    for lead, rows in R.items():
        k = [x["real"] for x in rows if x["real"].get("status") == "ok"]
        fp = [y["hit"] for y in k]
        print(f"CONTROL lead {lead}: real-paddle contacts that were real MISSES judged hit: {sum(fp)}/{len(fp)} = {mean_sem(fp)[0]:.1f} ± {mean_sem(fp)[1]:.1f}%")
    print(f"CONTROL known real hits (real paddle forced): {sum(hm)}/{len(hm)} judged hit = {mean_sem(hm)[0]:.1f} ± {mean_sem(hm)[1]:.1f}%")
