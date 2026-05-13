#!/usr/bin/env python3
"""Plot h(q) along a deterministic rollout (requires checkpoint)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import torch

from cbf_rl_navigation.cbf_core import compute_h_and_grad
from cbf_rl_navigation.env import NavEnv
from cbf_rl_navigation.ppo import ActorCritic, device


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("-o", type=Path, default=ROOT / "h_trajectory.png")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    env_kw = {**ckpt["env_kwargs"], "use_cbf_filter": False, "use_cbf_reward": False}
    env = NavEnv(**env_kw)
    obs, _ = env.reset(seed=args.seed)

    model = ActorCritic().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    hs = []
    done = False
    while not done:
        h, _ = compute_h_and_grad(env.q, env.obstacles, env.r_agent, env.L)
        hs.append(h)
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(device)
        with torch.no_grad():
            dist, _ = model(obs_t)
            action = dist.mean.squeeze(0).cpu().numpy()
        obs, _, term, trunc, _ = env.step(action)
        done = term or trunc

    plt.figure(figsize=(8, 3))
    plt.plot(hs, lw=1.5)
    plt.axhline(0.0, color="k", ls="--", alpha=0.5)
    plt.xlabel("step")
    plt.ylabel("h(q)")
    plt.title(f"h along trajectory ({ckpt.get('method', 'policy')})")
    plt.tight_layout()
    args.o.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.o, dpi=150)
    print(f"Saved {args.o}")


if __name__ == "__main__":
    main()
