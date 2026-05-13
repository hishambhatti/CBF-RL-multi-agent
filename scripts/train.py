#!/usr/bin/env python3
"""Train PPO on NavEnv for a named CBF-RL variant."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cbf_rl_navigation.env import NavEnv
from cbf_rl_navigation.ppo import device, train_ppo


METHODS = {
    "Nominal": (False, False),
    "Reward Only": (False, True),
    "Filter Only": (True, False),
    "Dual": (True, True),
}


def base_env_kwargs(domain_rand: bool, dr_scale: float) -> dict:
    return dict(
        world_size=10.0,
        n_obstacles=4,
        r_obs_range=(0.4, 0.8),
        r_agent=0.15,
        v_max=2.0,
        dt=0.05,
        max_steps=300,
        goal_radius=0.35,
        cbf_alpha=1.5,
        cbf_sigma=0.5,
        cbf_weight=100.0,
        domain_rand=domain_rand,
        dr_scale=dr_scale,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--method",
        choices=list(METHODS.keys()),
        default="Dual",
        help="Training variant",
    )
    p.add_argument("--total-timesteps", type=int, default=160_000)
    p.add_argument("--eval-interval", type=int, default=16_000)
    p.add_argument("--n-eval", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--domain-rand", action="store_true")
    p.add_argument("--dr-scale", type=float, default=0.2)
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs")
    p.add_argument("--cbf-weight", type=float, default=None, help="Override CBF reward weight")
    args = p.parse_args()

    use_filter, use_reward = METHODS[args.method]
    env_kw = base_env_kwargs(args.domain_rand, args.dr_scale)
    env_kw["use_cbf_filter"] = use_filter
    env_kw["use_cbf_reward"] = use_reward
    if args.cbf_weight is not None:
        env_kw["cbf_weight"] = args.cbf_weight

    out = args.out_dir / args.method.replace(" ", "_")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "env_kwargs.json", "w") as f:
        json.dump({k: (list(v) if isinstance(v, tuple) else v) for k, v in env_kw.items()}, f, indent=2)

    print(f"Device: {device}")
    print(f"Method: {args.method}  filter={use_filter}  reward={use_reward}")
    model, log = train_ppo(
        env_kw,
        total_timesteps=args.total_timesteps,
        eval_interval=args.eval_interval,
        n_eval=args.n_eval,
        label=args.method,
        verbose=True,
    )
    ckpt = out / "actor_critic.pt"
    torch_save = __import__("torch")
    torch_save.save(
        {
            "model_state_dict": model.state_dict(),
            "method": args.method,
            "env_kwargs": env_kw,
        },
        ckpt,
    )
    with open(out / "train_log.json", "w") as f:
        json.dump(log, f, indent=2)
    print(f"Saved checkpoint to {ckpt}")


if __name__ == "__main__":
    main()
