#!/usr/bin/env python3
"""Plot trajectory comparison for one or more checkpoints (same seed = same layout)."""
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

from cbf_rl_navigation.cbf_core import cbf_filter
from cbf_rl_navigation.env import NavEnv
from cbf_rl_navigation.ppo import ActorCritic, device


def make_env(env_kwargs: dict, seed: int) -> NavEnv:
    kw = {**env_kwargs, "use_cbf_filter": False, "use_cbf_reward": False}
    env = NavEnv(**kw)
    env.reset(seed=seed)
    return env


def rollout(model, env: NavEnv, runtime_filter: bool):
    obs = env._obs()
    traj = [env.q.copy()]
    done = False
    success = False
    collision = False
    while not done:
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(device)
        with torch.no_grad():
            dist, _ = model(obs_t)
            action = dist.mean.squeeze(0).cpu().numpy()
        if runtime_filter:
            action, _, _ = cbf_filter(
                action, env.q, env.obstacles, env.r_agent, env.L, env.alpha
            )
        obs, _, term, trunc, info = env.step(action)
        traj.append(env.q.copy())
        done = term or trunc
        if info["reached_goal"]:
            success = True
        if info["collision"]:
            collision = True
    return np.array(traj), success, collision


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "checkpoints",
        nargs="+",
        type=Path,
        help="One or more actor_critic.pt files",
    )
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("-o", "--output", type=Path, default=ROOT / "trajectory_comparison.png")
    args = p.parse_args()

    fig, ax = plt.subplots(figsize=(7, 7))

    first_env = None
    for ckpt_path in args.checkpoints:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        env_kw = ckpt["env_kwargs"]
        label = ckpt.get("method", ckpt_path.parent.name)
        model = ActorCritic().to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        env = make_env(env_kw, args.seed)
        if first_env is None:
            first_env = env
        else:
            env = make_env(env_kw, args.seed)

        traj, succ, coll = rollout(model, env, runtime_filter=False)
        m = "✓" if succ else "✗"
        ax.plot(traj[:, 0], traj[:, 1], lw=1.8, alpha=0.85, label=f"{label} {m}")

        if label in ("Filter Only", "Dual"):
            env2 = make_env(env_kw, args.seed)
            traj2, succ2, _ = rollout(model, env2, runtime_filter=True)
            m2 = "✓" if succ2 else "✗"
            ax.plot(
                traj2[:, 0],
                traj2[:, 1],
                lw=1.8,
                alpha=0.85,
                linestyle="--",
                label=f"{label} rt.filt. {m2}",
            )

    ax.set_xlim(0, first_env.L)
    ax.set_ylim(0, first_env.L)
    ax.set_aspect("equal")
    ax.set_title("Trajectory comparison")
    ax.grid(True, alpha=0.3)
    for ox, oy, r in first_env.obstacles:
        ax.add_patch(plt.Circle((ox, oy), r, color="red", alpha=0.85, zorder=3))
    ax.plot(*first_env.q, "ko", markersize=10, zorder=6, label="Start")
    ax.add_patch(
        plt.Circle(first_env.goal, first_env.goal_radius, color="gold", alpha=0.9, zorder=6)
    )
    ax.plot(*first_env.goal, "o", color="gold", markersize=10, markeredgecolor="black", zorder=7, label="Goal")
    ax.legend(loc="upper left", fontsize=8)
    plt.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.output, dpi=150, bbox_inches="tight")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
