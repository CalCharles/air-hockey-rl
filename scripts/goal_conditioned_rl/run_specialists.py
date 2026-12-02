"""Launch CRL "specialists": the baseline arm (no context) trained directly on ONE fixed DR parameter set each (no
randomization), all concurrently under MPS. Used to decide which environments are feasible (and as the
"trained directly on the target" reference for the DR-vs-specialist gap).

    .venv/bin/python -m scripts.goal_conditioned_rl.run_specialists --spec runs/crl/dr_feasibility/specialists.json \
        --root runs/crl/specialists [--only a,b] [--extra total_steps=12500000]

spec: {name: {"params": {param: value, ...}, ...}}. Each run: configs/crl/jg0_dr_context/baseline.yaml with the
parameters as sim_overrides and dr.scale ~ 0 (so every eval set is the same environment); finished runs are skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT = ["total_steps=12500000", "dr.scale=0.000001", "matmul_precision=high", "eval_every_rounds=2",
           "final_launches=2", "env_workers=8", "val_ood_sets=4"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--root", default="runs/crl/specialists")
    ap.add_argument("--only", default="")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    spec = json.loads(Path(a.spec).read_text())
    names = [n for n in spec if not a.only or n in a.only.split(",")]
    root = REPO / a.root
    root.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE="false", PYTHONUNBUFFERED="1", TF_CPP_MIN_LOG_LEVEL="2",
               CUDA_MPS_PIPE_DIRECTORY=f"/tmp/mps-{os.environ['USER']}/pipe", MPLCONFIGDIR=f"/tmp/{os.environ['USER']}_mpl")
    procs = []
    for n in names:
        run = root / f"{n}_s{a.seed}"
        if (run / "train.log").exists() and '"all_done": true' in (run / "train.log").read_text():
            print(f"[{n}] done already", flush=True)
            continue
        run.mkdir(parents=True, exist_ok=True)
        (run / "train.log").unlink(missing_ok=True)
        sets = [f"name=spec_{n}"] + DEFAULT + [f"sim_overrides.{k}={v}" for k, v in spec[n]["params"].items()] + a.extra
        cmd = [str(REPO / ".venv/bin/python"), "-m", "scripts.goal_conditioned_rl.train_jg0_dr", "--config",
               "configs/crl/jg0_dr_context/baseline.yaml", "--seed", str(a.seed), "--run-dir", str(run), "--set", *sets]
        procs.append((n, subprocess.Popen(cmd, cwd=REPO, env=env, stdout=open(run / "stdout.log", "w"),
                                          stderr=subprocess.STDOUT)))
        print(f"[{n}] started", flush=True)
        time.sleep(10)
    fail = 0
    for n, p in procs:
        rc = p.wait()
        fail += rc != 0
        print(f"[{n}] {'done' if rc == 0 else f'FAILED rc={rc}'} {time.strftime('%H:%M')}", flush=True)
    print(f"all done (failures: {fail})", flush=True)


if __name__ == "__main__":
    main()
