import json, os, sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
from scripts.analysis import sim_vs_real_isolated as S
import ghost_hits as G  # sim_window, events

D = ["eval_new_sim_T10000", "eval_new_sim_T10000_wsshift", "sysid_v2_real_workspace_original_hist4_ckpt1975000_newest_frame_maxr12_no_estop_count"]
GD = os.path.abspath(os.path.join(S.OUT, "gifs_paddle_3datasets"))

def one(args):
    r, ep, path = args
    S.paddle_lasthit_gif(r, ep, path, f"PADDLE: last hit -> episode end, mean err {100 * np.mean(r['last_hit']['err']):.1f} cm")
    sim, real, puck, bad = G.sim_window(r, ep)
    ds = np.linalg.norm(sim - puck, axis=1)
    es, s1 = G.events(ds, bad); er, _ = G.events(np.linalg.norm(real - puck, axis=1), bad)
    dm = np.where(bad, np.inf, ds)[s1:]
    return dict(gif=path, src=r["src"], dataset=r["dataset"], H=len(sim), mean_err_cm=100 * float(np.mean(r["last_hit"]["err"])),
                sim_ev=es, real_ev=er, sim_min_d=float(dm.min()) if len(dm) else float("inf"))

if __name__ == "__main__":
    os.makedirs(GD, exist_ok=True)
    P = [r for r in json.load(open(os.path.join(S.OUT, "paddle_raw.json"))) if r["dataset"] in D]
    eps = {e["src"]: e for e in S.load_episodes()}
    jobs = []
    for r in P:
        if not r["last_hit"]: continue
        n = r["src"].split("data/")[1].replace("/episode_hdf5/", "__").replace("/", "__").replace(".hdf5", "").replace(">", "gt") + ".gif"
        jobs.append((r, eps[r["src"]], os.path.join(GD, n)))
    with ProcessPoolExecutor(32) as ex: R = list(ex.map(one, jobs))
    nohit = [r["src"] for r in P if not r["last_hit"]]
    json.dump(dict(gifs=R, no_hit=nohit), open(os.path.join(GD, "index.json"), "w"), indent=1)
    print("episodes", len(P), "gifs", len(R), "no hit", len(nohit), {d[:20]: sum(r["dataset"] == d and not r["last_hit"] for r in P) for d in D})
    def rep(k, name):
        m = len(k); gs = sum(bool(x["sim_ev"]) for x in k); rs = sum(bool(x["real_ev"]) for x in k); b = sum(bool(x["sim_ev"]) and bool(x["real_ev"]) for x in k)
        print(f"{name:14s} n={m} ghost {gs} ({100*gs/m:.1f}%) events {sum(len(x['sim_ev']) for x in k)} | real {rs} ({100*rs/m:.1f}%) | both {b} ghost-only {gs-b} real-only {rs-b}")
    rep(R, "ALL3")
    for d in D: rep([x for x in R if x["dataset"] == d], d[:14])
    print("median first ghost step", np.median([x["sim_ev"][0] for x in R if x["sim_ev"]]), "median H", np.median([x["H"] for x in R]))
    md = np.array([x["sim_min_d"] for x in R if not x["sim_ev"]]); md = md[np.isfinite(md)]
    print("no-touch closest median %.1f cm, <15cm %d of %d" % (100*np.median(md), (md < .15).sum(), len(md)))
