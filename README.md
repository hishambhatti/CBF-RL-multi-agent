# CBF-RL navigation (paper-style)

Python replication of the **2D single-integrator navigation** ablations from [CBF-RL (arXiv:2510.14959)](https://arxiv.org/pdf/2510.14959): nominal, reward-only, filter-only, and **dual** (training-time CBF filter + Table II CBF reward). The env fixes two common notebook pitfalls: **CBF terms are evaluated at the pre-step pose** \(q_k\), and **\(r_{\mathrm{cbf}}\) is weighted only once** (no extra `* 100` in `step`).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run scripts from the repo root so `cbf_rl` is importable (the scripts prepend the repo root to `sys.path`).

## Train

```bash
python scripts/train.py --method dual --output-dir runs/dual --config configs/default.yaml
python scripts/train.py --method nominal --output-dir runs/nominal --config configs/default.yaml
# Paper-style dynamics noise:
python scripts/train.py --method dual --output-dir runs/dual_dr --domain-randomization --config configs/default.yaml
```

Tune `n_envs`, `total_timesteps`, and `ppo` in `configs/default.yaml`.

## Evaluate (task-only return; optional runtime filter)

```bash
python scripts/eval.py --method dual --model runs/dual/model --episodes 256 --out eval_dual_nofilt.json
python scripts/eval.py --method dual --model runs/dual/model --episodes 256 --runtime-filter --out eval_dual_rtfilt.json
```

## Report

```bash
python scripts/report.py eval_dual_nofilt.json eval_dual_rtfilt.json runs/
```

## Figures and video (2D “world”, not hardware)

```bash
python scripts/plot_trajectories.py \
  --series dual:runs/dual/model --series nominal:runs/nominal/model \
  --out trajectory_comparison.png

python scripts/render_mp4.py --method dual --model runs/dual/model --out rollout_dual.mp4
```

## Ablation matrix (training vs deployment)

| Script `--method` | Executes during training | Adds \(r_{\mathrm{cbf}}\) in training |
|-------------------|---------------------------|--------------------------------------|
| `nominal`         | \(v^{\mathrm{policy}}\)   | no                                   |
| `reward_only`     | \(v^{\mathrm{policy}}\)   | yes                                  |
| `filter_only`     | \(v^{\mathrm{safe}}\)     | no                                   |
| `dual`            | \(v^{\mathrm{safe}}\)     | yes                                  |

At evaluation, pass `--runtime-filter` to `eval.py` / `render_mp4.py` / `plot_trajectories.py` to match Table III “runtime filter” rows.

Multi-agent: set `n_agents` in `configs/default.yaml` (joint policy, decentralized CBF per agent).
