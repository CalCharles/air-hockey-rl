import json, os, sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
from scripts.analysis import sim_vs_real_isolated as S
from scripts.td3.helper import juggle_counter as J
import ghost_hits as G
from three_datasets import D

def classify(d_full, puck_x):
    """Juggle-counter events on a full-episode distance array: (contact centres, accepted juggles)."""
    ev = list(J._find_contact_event_centers(d_full))
    hits, last = [], -10**9
    for t in ev:
        if J._classify_event(t, puck_x, len(d_full)) == "juggle" and t - last >= J.COOLDOWN_FRAMES:
            hits.append(t); last = t
    return ev, hits

def one(args):
    r, ep = args
    pad, vel, puck, bad, act = S.episode_rows(ep)
    t0 = r["last_hit"]["t0"]
    sim, real, pk, b = G.sim_window(r, ep)
    T = len(pad)
    out = {}
    for name, p in (("ghost", sim), ("real", real)):
        d = np.full(T, np.inf)
        d[t0:t0 + len(p)] = np.linalg.norm(p - pk, axis=1)
        d[bad] = np.inf
        ev, hits = classify(d, puck[:, 0])
        out[name + "_contacts"] = [int(e - t0) for e in ev]
        out[name + "_hits"] = [int(h - t0) for h in hits]
    return dict(src=r["src"], dataset=r["dataset"], H=len(sim), **out)

if __name__ == "__main__":
    P = [r for r in json.load(open(os.path.join(S.OUT, "paddle_raw.json"))) if r["dataset"] in D and r["last_hit"]]
    eps = {e["src"]: e for e in S.load_episodes()}
    with ProcessPoolExecutor(32) as ex: R = list(ex.map(one, [(r, eps[r["src"]]) for r in P]))
    json.dump(R, open(os.path.join(S.OUT, "gifs_paddle_3datasets", "ghost_juggle_counter.json"), "w"), indent=1)
    def rep(k, nm):
        m = len(k)
        f = lambda key: sum(bool(x[key]) for x in k)
        print(f"{nm:14s} n={m} ghost contact {f('ghost_contacts')} ({100*f('ghost_contacts')/m:.1f}%) ghost HIT {f('ghost_hits')} ({100*f('ghost_hits')/m:.1f}%) | real contact {f('real_contacts')} real HIT {f('real_hits')}")
    rep(R, "ALL3")
    for d in D: rep([x for x in R if x["dataset"] == d], d[:14])
    for x in R:
        if x["ghost_hits"]: print("ghost hit:", x["src"].split("data/")[1], x["ghost_hits"], "contacts", x["ghost_contacts"])
