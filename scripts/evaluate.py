#!/usr/bin/env python3
"""Evaluate a saved policy checkpoint."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from cbf_rl_navigation.env import NavEnv
from cbf_rl_navigation.ppo import ActorCritic, device, evaluate_policy


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path, help="actor_critic.pt from train.py")
    p.add_argument("--n-episodes", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    env_kwargs = ckpt["env_kwargs"]
    model = ActorCritic().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    s0, c0 = evaluate_policy(model, env_kwargs, args.n_episodes, runtime_filter=False)
    s1, c1 = evaluate_policy(model, env_kwargs, args.n_episodes, runtime_filter=True)
    print(f"No runtime filter:  success={s0:.1%}  collision={c0:.1%}")
    print(f"With runtime CBF:   success={s1:.1%}  collision={c1:.1%}")

    out = args.checkpoint.parent / "eval_summary.json"
    with open(out, "w") as f:
        json.dump(
            {
                "n_episodes": args.n_episodes,
                "no_runtime_filter": {"success": s0, "collision": c0},
                "runtime_cbf": {"success": s1, "collision": c1},
            },
            f,
            indent=2,
        )
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
