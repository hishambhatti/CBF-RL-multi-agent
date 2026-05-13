import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal

from cbf_rl_navigation.cbf_core import cbf_filter
from cbf_rl_navigation.env import NavEnv


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


device = get_device()


class ActorCritic(nn.Module):
    def __init__(self, obs_dim=6, act_dim=2, hidden=(256, 256)):
        super().__init__()
        layers = []
        in_dim = obs_dim
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.Tanh()]
            in_dim = h
        self.trunk = nn.Sequential(*layers)
        self.actor_mean = nn.Linear(in_dim, act_dim)
        self.actor_log_std = nn.Parameter(torch.zeros(act_dim))
        self.critic = nn.Linear(in_dim, 1)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor_mean.weight, gain=0.01)

    def forward(self, obs):
        feat = self.trunk(obs)
        mean = self.actor_mean(feat)
        std = self.actor_log_std.exp().expand_as(mean)
        dist = Normal(mean, std)
        value = self.critic(feat).squeeze(-1)
        return dist, value

    @torch.no_grad()
    def act(self, obs_np):
        obs = torch.FloatTensor(obs_np).unsqueeze(0).to(device)
        dist, _ = self(obs)
        return dist.sample().squeeze(0).cpu().numpy()

    @torch.no_grad()
    def act_deterministic(self, obs_np):
        obs = torch.FloatTensor(obs_np).unsqueeze(0).to(device)
        dist, _ = self(obs)
        return dist.mean.squeeze(0).cpu().numpy()


class PPOBuffer:
    def __init__(self, size, obs_dim, act_dim):
        self.obs = np.zeros((size, obs_dim), np.float32)
        self.acts = np.zeros((size, act_dim), np.float32)
        self.rews = np.zeros(size, np.float32)
        self.vals = np.zeros(size, np.float32)
        self.log_ps = np.zeros(size, np.float32)
        self.dones = np.zeros(size, np.float32)
        self.ptr = 0
        self.size = size

    def store(self, obs, act, rew, val, log_p, done):
        i = self.ptr % self.size
        self.obs[i] = obs
        self.acts[i] = act
        self.rews[i] = rew
        self.vals[i] = val
        self.log_ps[i] = log_p
        self.dones[i] = done
        self.ptr += 1

    def finish_path(self, last_val=0.0, gamma=0.99, lam=0.95):
        n = min(self.ptr, self.size)
        vals = np.append(self.vals[:n], last_val)
        rews = self.rews[:n]
        dones = self.dones[:n]
        advantages = np.zeros(n, np.float32)
        gae = 0.0
        for t in reversed(range(n)):
            delta = rews[t] + gamma * vals[t + 1] * (1 - dones[t]) - vals[t]
            gae = delta + gamma * lam * (1 - dones[t]) * gae
            advantages[t] = gae
        returns = advantages + self.vals[:n]
        self.advantages = advantages
        self.returns = returns
        self.n = n

    def get(self):
        n = self.n
        adv = self.advantages
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        return (
            torch.FloatTensor(self.obs[:n]).to(device),
            torch.FloatTensor(self.acts[:n]).to(device),
            torch.FloatTensor(self.returns).to(device),
            torch.FloatTensor(adv).to(device),
            torch.FloatTensor(self.log_ps[:n]).to(device),
        )


@torch.no_grad()
def evaluate_policy(
    model,
    env_kwargs,
    n_episodes=200,
    runtime_filter=False,
):
    eval_kwargs = {**env_kwargs, "use_cbf_filter": False, "use_cbf_reward": False}
    env = NavEnv(**eval_kwargs)
    successes = 0
    collisions = 0
    for _ep in range(n_episodes):
        obs, _ = env.reset()
        ep_success = False
        ep_collision = False
        done = False
        while not done:
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(device)
            dist, _ = model(obs_t)
            action = dist.mean.squeeze(0).cpu().numpy()
            if runtime_filter:
                action, _, _ = cbf_filter(
                    action, env.q, env.obstacles, env.r_agent, env.L, alpha=env.alpha
                )
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
            if info["reached_goal"]:
                ep_success = True
            if info["collision"]:
                ep_collision = True
        successes += int(ep_success)
        collisions += int(ep_collision)
    env.close()
    return successes / n_episodes, collisions / n_episodes


def train_ppo(
    env_kwargs,
    total_timesteps=200_000,
    rollout_steps=2048,
    n_epochs=10,
    batch_size=256,
    lr=3e-4,
    gamma=0.99,
    lam=0.95,
    clip_eps=0.2,
    vf_coef=0.5,
    ent_coef=0.01,
    max_grad_norm=0.5,
    eval_interval=10_000,
    n_eval=100,
    label="agent",
    verbose=True,
):
    env = NavEnv(**env_kwargs)
    model = ActorCritic().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, eps=1e-5)
    buf = PPOBuffer(rollout_steps, 6, 2)
    log = {
        "timesteps": [],
        "ep_reward": [],
        "success_rate": [],
        "collision_rate": [],
    }

    obs, _ = env.reset()
    ep_rewards = []
    ep_rew_cur = 0.0
    total_steps = 0
    last_eval = 0

    while total_steps < total_timesteps:
        buf.ptr = 0
        for _ in range(rollout_steps):
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(device)
            with torch.no_grad():
                dist, val = model(obs_t)
                act = dist.sample()
                log_p = dist.log_prob(act).sum(-1)
            act_np = act.squeeze(0).cpu().numpy()
            next_obs, rew, term, trunc, info = env.step(act_np)
            done = float(term or trunc)
            buf.store(obs, act_np, rew, val.item(), log_p.item(), done)
            ep_rew_cur += rew
            total_steps += 1
            if term or trunc:
                ep_rewards.append(ep_rew_cur)
                ep_rew_cur = 0.0
                obs, _ = env.reset()
            else:
                obs = next_obs

        with torch.no_grad():
            _, last_val = model(torch.FloatTensor(obs).unsqueeze(0).to(device))
        buf.finish_path(last_val.item(), gamma, lam)
        obs_b, act_b, ret_b, adv_b, logp_b = buf.get()
        n = buf.n
        for _ in range(n_epochs):
            idx = torch.randperm(n, device=device)
            for start in range(0, n, batch_size):
                mb = idx[start : start + batch_size]
                dist_new, val_new = model(obs_b[mb])
                log_p_new = dist_new.log_prob(act_b[mb]).sum(-1)
                ratio = (log_p_new - logp_b[mb]).exp()
                surr1 = ratio * adv_b[mb]
                surr2 = ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv_b[mb]
                actor_loss = -torch.min(surr1, surr2).mean()
                vf_loss = ((val_new - ret_b[mb]) ** 2).mean()
                entropy = dist_new.entropy().sum(-1).mean()
                loss = actor_loss + vf_coef * vf_loss - ent_coef * entropy
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

        if total_steps - last_eval >= eval_interval:
            last_eval = total_steps
            successes, collisions = evaluate_policy(model, env_kwargs, n_eval)
            mean_ep_rew = float(np.mean(ep_rewards[-50:])) if ep_rewards else 0.0
            log["timesteps"].append(total_steps)
            log["ep_reward"].append(mean_ep_rew)
            log["success_rate"].append(successes)
            log["collision_rate"].append(collisions)
            if verbose:
                print(
                    f"[{label}] steps={total_steps:,}  rew={mean_ep_rew:.2f}  "
                    f"success={successes:.1%}  collision={collisions:.1%}"
                )

    env.close()
    return model, log
