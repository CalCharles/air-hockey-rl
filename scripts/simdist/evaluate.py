"""Evaluate an agent (TD3 expert, world-model base policy, or SimDist MPPI) in the source or target sim.

    # zero-shot SimDist planner in the target (original sysid-v2 hist4) sim
    .venv/bin/python -m scripts.simdist.evaluate --agent mppi --wm runs/simdist/wm/clean_seed4/best.pt \
        --env target --episodes 20 --horizon 2000 --out runs/simdist/eval/mppi_target_zeroshot
    # TD3 expert zero-shot baseline
    .venv/bin/python -m scripts.simdist.evaluate --agent expert --expert runs/td3/clean_juggle_g0995/seed4 \
        --env target --episodes 20 --horizon 2000 --out runs/simdist/eval/expert_target
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import torch

from scripts.simdist.common import SOURCE_CONFIG, TARGET_CONFIG, Expert, load_air_hockey_config
from scripts.simdist.planner import ExpertAgent, MPPIAgent, MPPIConfig, WMPolicyAgent
from scripts.simdist.rollout import format_summary, run_episodes, summarize
from scripts.simdist.world_model import load_world_model


def add_mppi_args(ap):
    for f in dataclasses.fields(MPPIConfig):
        ap.add_argument(f"--mppi-{f.name.replace('_', '-')}", type=float if f.type in ("float", "float | None") else int,
                        default=f.default, dest=f"mppi_{f.name}")


def mppi_config(cli) -> MPPIConfig:
    return MPPIConfig(**{f.name: getattr(cli, f"mppi_{f.name}") for f in dataclasses.fields(MPPIConfig)})


def resolve_env(name: str) -> str:
    return {"source": SOURCE_CONFIG, "target": TARGET_CONFIG}.get(name, name)


def build_agent(cli, device):
    if cli.agent == "expert":
        return ExpertAgent(Expert(cli.expert, with_critic=False))
    model, meta = load_world_model(cli.wm, device)
    if cli.agent == "wm_policy":
        return WMPolicyAgent(model, device)
    return MPPIAgent(model, device, mppi_config(cli), discount=meta["gamma"], seed=cli.seed_base)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", choices=["mppi", "wm_policy", "expert"], default="mppi")
    ap.add_argument("--wm", help="world model checkpoint (mppi / wm_policy)")
    ap.add_argument("--expert", help="TD3 run dir (expert)")
    ap.add_argument("--env", default="target", help="source | target | path to a sim config")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--horizon", type=int, default=2000)
    ap.add_argument("--seed-base", type=int, default=500000)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    add_mppi_args(ap)
    cli = ap.parse_args()
    torch.set_num_threads(4)

    out = Path(cli.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_air_hockey_config(resolve_env(cli.env))
    agent = build_agent(cli, cli.device)
    t0 = time.time()
    rows = run_episodes(agent, cfg, range(cli.seed_base, cli.seed_base + cli.episodes), cli.horizon)
    summary = summarize(rows)
    line = format_summary(f"{cli.agent} @ {cli.env}", summary)
    print(line + f"  [{time.time() - t0:.0f}s]", flush=True)
    (out / "results.json").write_text(json.dumps({"args": vars(cli), "summary": summary, "episodes": rows}, indent=1))
    (out / "summary.md").write_text(line + "\n")


if __name__ == "__main__":
    main()
