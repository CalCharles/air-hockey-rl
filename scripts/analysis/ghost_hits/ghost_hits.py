import json, os, numpy as np
from concurrent.futures import ProcessPoolExecutor
from scripts.analysis import sim_vs_real_isolated as S
from scripts.td3.helper import juggle_counter as J

TH = J.CONTACT_THRESH

def sim_window(r, ep):
    pad, vel, puck, bad, act = S.episode_rows(ep)
    t0, H = r["last_hit"]["t0"], r["last_hit"]["H"]
    ps = S.PaddleSim(); off = 0 if ep["paired"] else 1; ws = max(off, t0 - 10)
    pp = ep["frames"][ep["first"], 0:2] if (ep["paired"] and ws == 0) else pad[ws - 1]
    pv = ep["pre_vel"] if (ep["paired"] and ws == 0) else vel[ws - 1]
    ps.reset(pp, pv, [act[k] if k >= off else np.zeros(2) for k in range(ws - S.LATENCY, ws)])
    for k in range(ws, t0):
        ps.step(act[k]); ps.set_state(pad[k], vel[k])
    sim = np.array([ps.step(act[k]) for k in range(t0, t0 + H)])
    return sim, pad[t0:t0 + H], puck[t0:t0 + H], bad[t0:t0 + H]

def events(d, bad):
    """New contact events (d < TH) after the paddle has separated from the puck once (skips the tail of the last hit)."""
    d = d.copy(); d[bad] = np.inf
    sep = np.argmax(d >= TH) if np.any(d >= TH) else len(d)
    ev, inside = [], False
    for i in range(sep, len(d)):
        if d[i] < TH and not inside: ev.append(i); inside = True
        elif d[i] >= TH and np.isfinite(d[i]): inside = False
    return ev, int(sep)

def one(args):
    r, ep = args
    sim, real, puck, bad = sim_window(r, ep)
    es, s1 = events(np.linalg.norm(sim - puck, axis=1), bad)
    er, s2 = events(np.linalg.norm(real - puck, axis=1), bad)
    dmin_s = np.min(np.where(bad, np.inf, np.linalg.norm(sim - puck, axis=1))[s1:]) if s1 < len(sim) else np.inf
    return dict(src=r["src"], dataset=r["dataset"], H=len(sim), sim_ev=es, real_ev=er, sep=s1, occ_frac=float(bad.mean()),
                sim_min_d=float(dmin_s))

if __name__ == "__main__":
    P = json.load(open(os.path.join(S.OUT, "paddle_raw.json")))
    eps = {e["src"]: e for e in S.load_episodes()}
    jobs = [(r, eps[r["src"]]) for r in P if r["last_hit"]]
    with ProcessPoolExecutor(32) as ex: R = list(ex.map(one, jobs))
    json.dump(R, open(os.path.join(S.OUT, "gifs_paddle_all", "ghost_contacts.json"), "w"), indent=1)
    n = len(R)
    def rep(sel, name):
        k = [x for x in R if sel(x)]; m = len(k)
        if not m: return
        gs = sum(bool(x["sim_ev"]) for x in k); rs = sum(bool(x["real_ev"]) for x in k)
        both = sum(bool(x["sim_ev"]) and bool(x["real_ev"]) for x in k)
        print(f"{name:42s} n={m:3d} ghost-contact {gs:3d} ({100*gs/m:5.1f}%) events {sum(len(x['sim_ev']) for x in k):3d} | real-contact {rs:3d} ({100*rs/m:5.1f}%) | both {both}")
    rep(lambda x: True, "ALL")
    for d in sorted({x["dataset"] for x in R}): rep(lambda x, d=d: x["dataset"] == d, d)
    print("ghost-only windows:", sum(bool(x["sim_ev"]) and not x["real_ev"] for x in R), " real-only:", sum(bool(x["real_ev"]) and not x["sim_ev"] for x in R))
    print("first ghost contact step (median):", np.median([x["sim_ev"][0] for x in R if x["sim_ev"]]))
    print("never separates:", sum(x["sep"] >= x["H"] for x in R), " mean occluded frac %.2f" % np.mean([x["occ_frac"] for x in R]))
    md = np.array([x["sim_min_d"] for x in R if not x["sim_ev"]]); md = md[np.isfinite(md)]
    print("no-contact windows: closest ghost approach median %.1f cm, within 15 cm: %d" % (100*np.median(md), (md < .15).sum()))
