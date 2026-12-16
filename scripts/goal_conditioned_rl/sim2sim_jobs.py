"""Job queue for sim2sim round 1 (plan: notes/scratch/experiments/2026-12-09_06-51_crl-sim2sim-id-ood-noisy-scaling-plan.md):
20 pretraining runs (5 seeds x 4 arms, DR over the ID set), 20 warm-buffer fills (each after its pretraining run, from
the final checkpoint) and 15 specialists (one per target, its own sim), spread over the midi hosts.

GPU rule (memory: only fully idle GPUs): a GPU takes a job only if every process on it is one of ours, and, when it has
no processes at all, it is idle (utilisation <= 5 %, memory <= 100 MiB). A GPU holding someone else's memory, even at
0 % utilisation, is skipped. At most --per-gpu of our jobs per GPU. A host must also have CPU headroom (1-min load
average + 16 <= cores). Checked again right before every launch.

Each job runs detached on its host (setsid nohup); state in <root>/state.json, log in <root>/queue.log. A job is done
when its log has '"all_done": true'; a dead job that is not done is retried (its old dir moved to <dir>.fail<n>), up
to --tries times. Jobs: pretraining first (seed-major), then specialists; a fill starts as soon as its run is done.

    nohup setsid .venv-jax/bin/python -m scripts.goal_conditioned_rl.sim2sim_jobs run > /dev/null 2>&1 &

Adaptation (plan section 5, to 200k target steps): --stage adapt --adapt-setting s2 [s1_ood s1_id] --root runs/crl/s2s_queue_adapt_s2
queues one adapt_warm_jg0_dr job per (arm, seed, target), seed-major, from the final checkpoint and its warm buffer.
--gpus host:index ... restricts launches to those GPUs (the idle rule still applies).
    .venv-jax/bin/python -m scripts.goal_conditioned_rl.sim2sim_jobs status
    ... run --only pretrain/baseline_s0 --root runs/crl/s2s_smoke --set total_steps=1000000   (smoke)
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HOSTS = ("midi-01", "midi-02", "midi-03")
ARMS = ("baseline", "ctx_critic", "ctx_actor_critic", "oracle_actor_critic")
PY = ".venv-jax/bin/python"
ENV = "XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2 MPLCONFIGDIR=/tmp/rohanp_mpl"


EVAL_AT = [5000, 10000, 20000, 30000, 50000, 75000, 100000, 150000, 200000,
           300000, 500000, 750000, 1000000, 1500000, 2000000]  # the last six only for budgets > 200k


def adapt_jobs(a):
    targets = json.loads((REPO / "configs/crl/sim2sim/targets.json").read_text())
    root = a.runs
    out = []
    for setting, seed in ((st, sd) for st in a.adapt_setting for sd in a.seeds):  # settings in the given order
        for tname in targets["settings"][setting]["targets"]:
            for arm in a.arms:
                name = f"{arm}_s{seed}"
                rd = f"{root}/{a.adapt_dir}/{setting}/{name}_{tname}"
                cmd = [PY, "-m", "scripts.goal_conditioned_rl.adapt_warm_jg0_dr", "--run", f"{root}/pretrain/{name}",
                       "--out", rd, "--checkpoint", "final_policy", "--load-replay",
                       f"{root}/warm/{name}/warm_replay.npz", "--s2s-setting", setting, "--targets", tname,
                       "--conditions", "append_target", "--budget", str(a.adapt_budget),
                       "--updates", str(a.adapt_budget // 10), "--chunks", str(a.adapt_budget // 5000),
                       "--eval-at", *[str(x) for x in EVAL_AT if x <= a.adapt_budget],
                       "--milestones", *[str(x) for x in (a.milestones or (20000, 200000)) if x <= a.adapt_budget],
                       "--source-eval", "--env-workers", "6"]
                out.append(dict(id=f"{a.adapt_dir}/{setting}/{name}_{tname}", dir=rd, log=f"{rd}/adapt.log", cmd=cmd,
                                after=None))
    if a.only:
        keep = set(a.only.split(","))
        out = [j for j in out if j["id"] in keep]
    return out


def jobs(a):
    if a.stage == "adapt":
        return adapt_jobs(a)
    targets = json.loads((REPO / "configs/crl/sim2sim/targets.json").read_text())
    root = a.runs
    out = []
    extra = [f"{s}" for s in a.set]
    for seed in a.seeds:
        for arm in ARMS:
            name = f"{arm}_s{seed}"
            rd = f"{root}/pretrain/{name}"
            cmd = [PY, "-m", "scripts.goal_conditioned_rl.train_jg0_dr", "--config", f"configs/crl/sim2sim_id/{arm}.yaml",
                   "--seed", str(seed), "--run-dir", rd] + (["--set", *extra] if extra else [])
            out.append(dict(id=f"pretrain/{name}", dir=rd, log=f"{rd}/train.log", cmd=cmd, after=None))
            wd = f"{root}/warm/{name}"
            cmd = [PY, "-m", "scripts.goal_conditioned_rl.adapt_warm_jg0_dr", "--run", rd, "--out", wd,
                   "--checkpoint", "final_policy", "--fill-only", "--save-replay", "--env-workers", "8",
                   "--fill-workers", "12"]
            out.append(dict(id=f"fill/{name}", dir=wd, log=f"{wd}/adapt.log", cmd=cmd, after=f"pretrain/{name}"))
    sims = targets["sims"]
    for sname, sv in targets["settings"].items():
        sim = sims[sv["sim"]]
        for tname, params in sv["targets"].items():
            rd = f"{root}/specialists/{tname}_s0"
            sets = [f"name=spec_{tname}", f"action_latency={sim['action_latency']}"]
            sets += [f"sim_overrides.{k}={str(v).lower() if isinstance(v, bool) else v}"
                     for k, v in sim["sim_overrides"].items()]
            sets += [f"sim_overrides.{k}={v!r}" for k, v in params.items()] + extra
            cmd = [PY, "-m", "scripts.goal_conditioned_rl.train_jg0_dr", "--config",
                   "configs/crl/sim2sim_spec/specialist.yaml", "--seed", "0", "--run-dir", rd, "--set", *sets]
            out.append(dict(id=f"spec/{tname}", dir=rd, log=f"{rd}/train.log", cmd=cmd, after=None))
    if a.only:
        keep = set(a.only.split(","))
        out = [j for j in out if j["id"] in keep]
    order = {"fill": 0, "pretrain": 1, "spec": 2}
    return sorted(out, key=lambda j: order[j["id"].split("/")[0]])


def sh(host, cmd, timeout=60):
    r = subprocess.run(["ssh", "-o", "ConnectTimeout=10", "-o", "BatchMode=yes", host, cmd], capture_output=True,
                       text=True, timeout=timeout)
    return r.returncode, r.stdout


def host_state(host):
    """-> (gpus: [dict(index, util, mem, pids, foreign_mem)], cores, load1, mem_avail_gb) or None if unreachable."""
    q = ("nproc; cat /proc/loadavg; awk '/MemAvailable/ {print $2}' /proc/meminfo; "
         "nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.used --format=csv,noheader,nounits; echo SEPSEP; "
         "nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader,nounits; echo SEPSEP; "
         "ps -eo pid=,user=,comm= ")
    try:
        rc, out = sh(host, q)
    except subprocess.TimeoutExpired:
        return None
    if rc != 0:
        return None
    head, apps, ps = out.split("SEPSEP")
    lines = head.strip().splitlines()
    cores, load1, mem_avail = int(lines[0]), float(lines[1].split()[0]), int(lines[2]) / 1048576
    owner = {int(l.split()[0]): l.split()[1] for l in ps.strip().splitlines() if len(l.split()) >= 2}
    comm = {int(l.split()[0]): l.split()[2] for l in ps.strip().splitlines() if len(l.split()) >= 3}
    gpus = {}
    for l in lines[3:]:
        idx, uuid, util, mem = [x.strip() for x in l.split(",")]
        gpus[uuid] = dict(index=int(idx), util=float(util), mem=float(mem), ours=0, foreign=0, ours_mem=0.0)
    for l in apps.strip().splitlines():
        uuid, pid, mem = [x.strip() for x in l.split(",")]
        g = gpus.get(uuid)
        if g is None:
            continue
        if comm.get(int(pid), "").startswith("nvidia-cuda-mps") and float(mem) <= 100:  # ps truncates comm
            g["mem"] -= float(mem)  # another user's idle MPS daemon (midi-03: ~28 MiB on every GPU) is not a job
            continue
        if owner.get(int(pid)) == "rohanp":
            g["ours"] += 1
            g["ours_mem"] += float(mem)
        else:
            g["foreign"] += 1
    return list(gpus.values()), cores, load1, mem_avail


def eligible(g):
    if g["foreign"]:
        return False
    if g.get("starting"):  # our job is starting (no CUDA context yet): nobody else may be on it
        return g["mem"] <= 300
    if g["ours"] == 0:
        return g["util"] <= 5 and g["mem"] <= 100
    return g["mem"] - g["ours_mem"] <= 300  # nothing hidden (other containers) next to our processes


def is_done(j):
    p = REPO / j["log"]
    return p.exists() and '"all_done": true' in p.read_text()


def alive(host, pid):
    try:
        rc, _ = sh(host, f"kill -0 {pid} 2>/dev/null")
        return rc == 0
    except subprocess.TimeoutExpired:
        return True  # unknown: assume still running


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "status"])
    ap.add_argument("--root", default="runs/crl/s2s_queue", help="queue state + logs")
    ap.add_argument("--runs", default="runs/crl/s2s", help="job output root")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--only", default="", help="comma-separated job ids")
    ap.add_argument("--set", nargs="*", default=[], help="extra --set overrides for the train_jg0_dr jobs (smoke)")
    ap.add_argument("--hosts", nargs="+", default=list(HOSTS))
    ap.add_argument("--per-gpu", type=int, default=3)
    ap.add_argument("--tries", type=int, default=5)
    ap.add_argument("--min-host-ram-gb", type=float, default=40.0,
                    help="launch only while the host's MemAvailable is at least this (host OOM kills our jobs)")
    ap.add_argument("--job-ram-gb", type=float, default=8.0, help="RAM budgeted per launched job")
    ap.add_argument("--poll", type=int, default=120)
    ap.add_argument("--stage", default="round1", choices=["round1", "adapt"])
    ap.add_argument("--adapt-setting", nargs="+", default=["s2"], choices=["s1_id", "s1_ood", "s2"],
                    help="settings to queue, in priority order (all of one before the next)")
    ap.add_argument("--adapt-budget", type=int, default=200000)
    ap.add_argument("--gpus", nargs="*", default=[], help="only these GPUs, as host:index")
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS, help="adapt stage: arms to queue")
    ap.add_argument("--adapt-dir", default="adapt", help="adapt stage: runs go to <runs>/<adapt-dir>/<setting>/")
    ap.add_argument("--milestones", type=int, nargs="*", default=[],
                    help="adapt stage: checkpoint milestones (default 20k, 200k)")
    a = ap.parse_args()
    root = REPO / a.root
    root.mkdir(parents=True, exist_ok=True)
    state_f = root / "state.json"
    state = json.loads(state_f.read_text()) if state_f.exists() else {}
    J = jobs(a)

    if a.cmd == "status":
        for j in J:
            s = state.get(j["id"], {})
            st = "done" if is_done(j) else s.get("status", "queued")
            last = ""
            p = REPO / j["log"]
            if p.exists() and st != "done":
                ls = p.read_text().strip().splitlines()
                last = ls[-1][:110] if ls else ""
            print(f"{j['id']:32s} {st:8s} {s.get('host', ''):8s} gpu{s.get('gpu', '-')!s:2s} tries {s.get('tries', 0)} "
                  f"{s.get('started', '')}  {last}")
        return

    logf = open(root / "queue.log", "a")

    def log(msg):
        logf.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
        logf.flush()

    def save():
        state_f.write_text(json.dumps(state, indent=1))

    log(f"queue start: {len(J)} jobs, hosts {a.hosts}, per-gpu {a.per_gpu}")
    idle_prev, warned = set(), set()  # fresh GPUs seen idle at the previous poll; shared-GPU warnings given
    while True:
        # bookkeeping
        n_left = 0
        for j in J:
            s = state.setdefault(j["id"], dict(status="queued", tries=0))
            if s["status"] == "done":
                continue
            if is_done(j):
                if s["status"] != "done":
                    log(f"{j['id']} done ({s.get('host')}/gpu{s.get('gpu')})")
                s["status"] = "done"
                continue
            n_left += 1
            if s["status"] == "running" and not alive(s["host"], s["pid"]):
                log(f"{j['id']} died on {s['host']}/gpu{s['gpu']} (try {s['tries']})")
                d = REPO / j["dir"]
                if d.exists():
                    d.rename(d.with_name(d.name + f".fail{s['tries']}"))
                s["status"] = "failed" if s["tries"] >= a.tries else "queued"
        save()
        if n_left == 0:
            log("all jobs done")
            return
        # launch
        ready = [j for j in J if state[j["id"]]["status"] == "queued"
                 and (j["after"] is None or state.get(j["after"], {}).get("status") == "done")]
        idle_now = set()
        for host in a.hosts:
            hs = host_state(host)
            if hs is None:
                continue
            gpus, cores, load1, mem_avail = hs
            for g in gpus:  # our running jobs per GPU from the state (a just-launched job may not show yet)
                n_state = sum(1 for v in state.values() if v.get("status") == "running" and v.get("host") == host
                              and v.get("gpu") == g["index"])
                g["ours"] = max(g["ours"], n_state)
                if n_state and not g["ours_mem"] and not g["foreign"]:
                    g["starting"] = True
                key = (host, g["index"])
                if g["ours"] and g["foreign"] and key not in warned:  # someone joined a GPU we are on
                    log(f"WARNING {host}/gpu{g['index']}: another user's process is now on a GPU running our jobs")
                    warned.add(key)
                if not g["ours"] and eligible(g):
                    idle_now.add(key)
            allowed = {tuple(x.split(":")) for x in a.gpus}
            caps = {}  # <root>/gpu_caps.json, re-read every poll: {"host:index": max queue jobs on that GPU}
            try:
                caps = json.loads((root / "gpu_caps.json").read_text())
            except FileNotFoundError:
                pass
            except Exception as e:  # noqa: BLE001
                log(f"WARNING gpu_caps.json unreadable ({e}); ignoring it")
            for g in sorted(gpus, key=lambda g: g["ours"]):
                if allowed and (host, str(g["index"])) not in allowed:
                    continue
                # a GPU without our jobs must have been idle at the previous poll too (another user's job may be
                # starting up and not have allocated memory yet)
                fresh_ok = g["ours"] > 0 or (host, g["index"]) in idle_prev
                cap = caps.get(f"{host}:{g['index']}")
                n_q = sum(1 for v in state.values() if v.get("status") == "running" and v.get("host") == host
                          and v.get("gpu") == g["index"])  # this queue's own jobs (not side jobs)
                while (ready and fresh_ok and eligible(g) and g["ours"] < a.per_gpu
                       and (cap is None or n_q < int(cap)) and load1 + 16 <= cores
                       and mem_avail >= a.min_host_ram_gb):
                    j = ready.pop(0)
                    s = state[j["id"]]
                    d = REPO / j["dir"]
                    d.mkdir(parents=True, exist_ok=True)
                    cmd = (f"cd {REPO} && {ENV} CUDA_VISIBLE_DEVICES={g['index']} setsid nohup "
                           f"{' '.join(shlex.quote(c) for c in j['cmd'])} > {shlex.quote(str(d / 'stdout.log'))} "
                           f"2>&1 < /dev/null & echo $!")
                    try:
                        rc, out = sh(host, cmd)
                    except subprocess.TimeoutExpired:
                        rc, out = 1, ""
                    if rc != 0 or not out.strip().isdigit():
                        log(f"{j['id']} launch on {host}/gpu{g['index']} failed (rc {rc})")
                        ready.insert(0, j)
                        break
                    s.update(status="running", host=host, gpu=g["index"], pid=int(out.strip()), tries=s["tries"] + 1,
                             started=time.strftime("%m-%d %H:%M"))
                    g["ours"] += 1
                    n_q += 1
                    g["starting"] = g.get("starting") or not g["ours_mem"]
                    load1 += 12
                    mem_avail -= a.job_ram_gb
                    log(f"{j['id']} started on {host}/gpu{g['index']} pid {s['pid']} (try {s['tries']})")
                    save()
                    time.sleep(20)
        idle_prev = idle_now
        time.sleep(a.poll)


if __name__ == "__main__":
    main()
