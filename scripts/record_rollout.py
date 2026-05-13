#!/usr/bin/env python3
"""Record an MP4 of a single evaluation rollout (matplotlib + ffmpeg)."""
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
from matplotlib import animation

from cbf_rl_navigation.cbf_core import cbf_filter
from cbf_rl_navigation.env import NavEnv
from cbf_rl_navigation.ppo import ActorCritic, device


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("-o", "--output", type=Path, default=ROOT / "rollout.mp4")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--runtime-filter", action="store_true")
    p.add_argument("--fps", type=int, default=20)
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    env_kw = {**ckpt["env_kwargs"], "use_cbf_filter": False, "use_cbf_reward": False}
    env = NavEnv(**env_kw)
    env.reset(seed=args.seed)

    model = ActorCritic().to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    obs, _ = env.reset(seed=args.seed)
    traj = [env.q.copy()]
    done = False
    while not done:
        obs_t = torch.FloatTensor(obs).unsqueeze(0).to(device)
        with torch.no_grad():
            dist, _ = model(obs_t)
            action = dist.mean.squeeze(0).cpu().numpy()
        if args.runtime_filter:
            action, _, _ = cbf_filter(
                action, env.q, env.obstacles, env.r_agent, env.L, env.alpha
            )
        obs, _, term, trunc, info = env.step(action)
        traj.append(env.q.copy())
        done = term or trunc

    traj = np.array(traj)
    L = env.L

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.set_xlim(0, L)
    ax.set_ylim(0, L)
    ax.set_aspect("equal")
    title = ckpt.get("method", "policy")
    ax.set_title(f"{title} — {'rt CBF' if args.runtime_filter else 'no rt filter'}")

    for ox, oy, r in env.obstacles:
        ax.add_patch(plt.Circle((ox, oy), r, color="red", alpha=0.75))
    goal_patch = plt.Circle(env.goal, env.goal_radius, color="gold", alpha=0.9)
    ax.add_patch(goal_patch)
    (robot_dot,) = ax.plot([], [], "bo", markersize=8)
    (trail_line,) = ax.plot([], [], "b-", lw=1.2, alpha=0.7)

    def init():
        robot_dot.set_data([], [])
        trail_line.set_data([], [])
        return robot_dot, trail_line

    def update(i):
        robot_dot.set_data([traj[i, 0]], [traj[i, 1]])
        trail_line.set_data(traj[: i + 1, 0], traj[: i + 1, 1])
        return robot_dot, trail_line

    anim = animation.FuncAnimation(
        fig,
        update,
        frames=len(traj),
        init_func=init,
        blit=True,
        interval=1000 / args.fps,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        anim.save(args.output, writer=animation.FFMpegWriter(fps=args.fps))
        print(f"Saved {args.output}")
    except Exception as e:
        print("FFmpeg writer failed:", e)
        gif = args.output.with_suffix(".gif")
        anim.save(gif, writer="pillow", fps=args.fps)
        print(f"Saved GIF instead: {gif}")
    plt.close(fig)


if __name__ == "__main__":
    main()
