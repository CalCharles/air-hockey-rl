"""Run one historical cap-7000 TD3 specialist on fixed Box2D physics.

Use from the repository root. See docs/s2-sustained-oracle.md for the launch,
selection and evaluation protocols. Keep the output directory unique per sweep.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

import yaml

from . import scratch_newsim_orchestrator as historical

REPO = Path(__file__).resolve().parents[2]
RECORDED = REPO / "latest_models/ceiling/newsim_scratch_cap7000_swa"
TARGETS = json.loads((REPO / "configs/crl/sim2sim/targets.json").read_text())
PHYSICS = TARGETS["settings"]["s2"]["targets"]
NOMINAL = REPO / "configs/new_juggle/sysid_v2_hist4_realplant.yaml"
INTERVAL = 100_000


def now():
    return datetime.now(timezone.utc).isoformat()


def write_json(file, value):
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(file)


def load(file):
    return yaml.safe_load(file.read_text())


def recipe(target, seed):
    """Derive a fixed target from the actual archived recipe. No DR or gain correction."""
    if target not in (*PHYSICS, "proxy") or seed not in range(5):
        raise ValueError((target, seed))
    args = load(historical.GEN / f"cap7000_s{seed}.yaml")
    config = load(historical.GEN / "cap7000_sim.yaml")
    recorded = RECORDED / f"seed{seed}"
    expected = load(recorded / "args_actor_training.yaml")
    differences = {k: (v, expected.get(k)) for k, v in args.items() if k not in expected or expected[k] != v}
    if differences or config != load(recorded / "config.yaml"):
        raise ValueError(f"Reference recipe changed: {differences}")
    env = config["air_hockey"]
    noisy = TARGETS["sims"]["noisy"]
    assert env["simulator"] == "box2d" and not env.get("domain_random", False)
    assert env["max_timesteps"] == 7000 and args["action_latency_steps"] == noisy["action_latency"] == 2
    assert args["model_path"] is None and args["total_timesteps"] == historical.MAX_STEPS
    assert args["checkpoint_interval"] == INTERVAL and args["rma_mode"] == "history_privileged"
    params = env["simulator_params"]
    assert all(params[k] == v for k, v in noisy["sim_overrides"].items())
    assert params == load(NOMINAL)["air_hockey"]["simulator_params"]
    if target != "proxy":
        assert len(PHYSICS[target]) == 10 and set(PHYSICS[target]) <= params.keys()
        params.update(PHYSICS[target])
    return args, config


def validate_effective(run, target, seed):
    """Audit defaulted trainer settings too, including the shaping thresholds."""
    expected = load(RECORDED / f"seed{seed}" / "args_actor_training.yaml")
    actual = load(run / "args.yaml")
    skip = {"args_file", "run_name", "config", "log_parent_dir", "stop_file"}
    diff = {
        k: (expected.get(k), actual.get(k))
        for k in (expected.keys() | actual.keys()) - skip
        if k not in actual or k not in expected or expected[k] != actual[k]
    }
    if diff or load(run / "config.yaml") != recipe(target, seed)[1]:
        raise ValueError(f"Effective trainer recipe mismatch: {diff}")


def session(root, target, seed):
    return root.resolve() / f"{target}_s{seed}"


def prepare(root, target, seed):
    job = session(root, target, seed)
    args, config = recipe(target, seed)
    job.mkdir(parents=True, exist_ok=True)
    args.update(
        config=str(job / "sim.yaml"),
        run_name=job.name,
        log_parent_dir=str(job / "train"),
        stop_file=str(job / "stop"),
    )
    for file, obj in [(job / "sim.yaml", config), (job / "run.yaml", args)]:
        if file.exists():
            if load(file) != obj:
                raise ValueError(f"Conflicting settings in {file}")
        else:
            file.write_text(yaml.safe_dump(obj, sort_keys=False))
    return job


def decision(run, step):
    ok, change = historical.convergence(run, step)
    if "took_off" not in change:
        raise ValueError(f"Incomplete convergence data at {step}: {change}")
    stop = None
    if ok:
        stop = "converged"
    elif not change["took_off"] and step >= historical.STUCK_STOP:
        stop = "low_return"
    elif step + historical.STEP_CHECK > historical.MAX_STEPS:
        stop = "budget"
    return dict(step=step, converged=ok, change=change, stop=stop)


def average(job, step):
    """Exactly the historical SWA rule on the inclusive final 40% of checkpoints."""
    run = job / "train"
    lo = round(0.6 * step / INTERVAL) * INTERVAL
    paths = [run / f"checkpoint_{k}" for k in range(lo, step + 1, INTERVAL)]
    for path in paths:
        if not (path / "model.pth").is_file():
            raise FileNotFoundError(path)
    output = job / "swa"
    if not output.exists():
        result = subprocess.run(
            [sys.executable, str(historical.SWA), str(job / "average_tmp"), str(run), str(lo), str(step)],
            check=True,
            capture_output=True,
            text=True,
        )
        folder = next((job / "average_tmp").glob("*/model.pth")).parent
        if len((folder / "sources.txt").read_text().splitlines()) != len(paths):
            raise ValueError(result.stdout)
        folder.rename(output)
    return {"window": [lo, step], "n": len(paths), "raw": str(paths[-1].relative_to(job)), "swa": "swa"}


def train(root, target, seed):
    job = prepare(root, target, seed)
    run = job / "train"
    state_path = job / "status.json"
    if (job / "selection.json").exists():
        return
    if run.exists():
        raise FileExistsError(f"{run} exists. Inspect status and use finish for a stopped run.")
    state = dict(
        target=target,
        seed=seed,
        host=socket.gethostname(),
        gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
        started=now(),
        phase="training",
        step=0,
        checks=[],
        commit=os.environ.get("ORACLE_COMMIT")
        or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
    )
    write_json(state_path, state)
    gate = historical.FIRST_CHECK
    with (job / "train.log").open("w") as log:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-m",
                "scripts.rma.train_base_policy",
                "--args-file",
                str(job / "run.yaml"),
            ],
            cwd=REPO,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        state["pid"] = proc.pid
        try:
            with (job / "train.log").open() as reader:
                while proc.poll() is None:
                    if "verified" not in state and (run / "rma_meta.json").exists():
                        validate_effective(run, target, seed)
                        state["verified"] = True
                    for line in reader:
                        match = re.match(r"Step (\d+): SPS (\d+)", line)
                        if match:
                            state.update(step=int(match[1]) + 1, sps=int(match[2]))
                    if gate < historical.MAX_STEPS and historical.ckpt_ready(run, gate):
                        check = decision(run, gate)
                        state["checks"].append(check)
                        print(job.name, check, flush=True)
                        if check["stop"]:
                            state["phase"] = "stopping"
                            (job / "stop").touch()
                            gate = historical.MAX_STEPS
                        else:
                            gate += historical.STEP_CHECK
                    state.update(updated=now(), next_check=gate)
                    write_json(state_path, state)
                    time.sleep(10)
            if proc.returncode:
                raise RuntimeError((job / "train.log").read_text()[-3000:])
        except BaseException as exc:
            if proc.poll() is None:
                proc.terminate()
                proc.wait()
            state.update(phase="error", error=str(exc), updated=now())
            write_json(state_path, state)
            raise
    state.update(phase="trained", updated=now())
    write_json(state_path, state)
    finish(job)


def finish(job):
    """Idempotent postprocessing after the trainer finishes."""
    state = json.loads((job / "status.json").read_text())
    run = job / "train"
    validate_effective(run, state["target"], state["seed"])
    if not (run / "training_state.pth").is_file() or state["phase"] not in {"trained", "selected"}:
        raise ValueError("Training did not end cleanly")
    if not state["checks"] or not state["checks"][-1]["stop"]:
        # The trainer exits before checkpoint_15000000. The historical driver
        # selects the last numbered checkpoint, which is 14.9M in that case.
        step = historical.MAX_STEPS - INTERVAL
        state["checks"].append(decision(run, step))
    chosen = state["checks"][-1]
    outputs = average(job, chosen["step"])
    state.update(phase="selected", updated=now(), selected=chosen["step"])
    write_json(job / "status.json", state)
    write_json(job / "selection.json", dict(**chosen, **outputs))
    print(job.name, outputs, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "train", "finish"))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--target", choices=(*PHYSICS, "proxy"), required=True)
    p.add_argument("--seed", type=int, choices=range(5), required=True)
    a = p.parse_args()
    if a.command == "prepare":
        print(prepare(a.root, a.target, a.seed))
    elif a.command == "train":
        train(a.root, a.target, a.seed)
    else:
        finish(session(a.root, a.target, a.seed))


if __name__ == "__main__":
    main()
