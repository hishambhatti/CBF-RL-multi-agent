import numpy as np
import gymnasium as gym
from gymnasium import spaces

from cbf_rl_navigation.cbf_core import cbf_filter, cbf_reward, compute_h_and_grad


class NavEnv(gym.Env):
    """
    2D single-integrator navigation (Gymnasium API).

    Observation: [qx, qy, gx, gy, rel_x, rel_y] normalized by world size.
    Action: [vx, vy] clipped to [-v_max, v_max].
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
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
        use_cbf_filter=False,
        use_cbf_reward=False,
        domain_rand=False,
        dr_scale=0.2,
        seed=None,
    ):
        super().__init__()
        self.L = float(world_size)
        self.n_obs = int(n_obstacles)
        self.r_obs_range = r_obs_range
        self.r_agent = float(r_agent)
        self.v_max = float(v_max)
        self.dt = float(dt)
        self.max_steps = int(max_steps)
        self.goal_radius = float(goal_radius)
        self.alpha = float(cbf_alpha)
        self.sigma = float(cbf_sigma)
        self.cbf_weight = float(cbf_weight)
        self.use_cbf_filter = use_cbf_filter
        self.use_cbf_reward = use_cbf_reward
        self.domain_rand = domain_rand
        self.dr_scale = float(dr_scale)
        self.rng = np.random.default_rng(seed)

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(6,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-v_max, high=v_max, shape=(2,), dtype=np.float32
        )

        self.obstacles = []
        self.q = None
        self.goal = None
        self.step_count = 0
        self.prev_dist = 0.0

    def _sample_free_point(self, existing_pts, min_dist=1.0):
        for _ in range(1000):
            p = self.rng.uniform(self.r_agent + 0.2, self.L - self.r_agent - 0.2, size=2)
            clear = True
            for (ox, oy, r_o) in self.obstacles:
                if np.linalg.norm(p - np.array([ox, oy])) < r_o + self.r_agent + 0.3:
                    clear = False
                    break
            for ep in existing_pts:
                if np.linalg.norm(p - ep) < min_dist:
                    clear = False
                    break
            if clear:
                return p
        return self.rng.uniform(1.0, self.L - 1.0, size=2)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.obstacles = []
        for _ in range(self.n_obs):
            for _ in range(200):
                r = self.rng.uniform(*self.r_obs_range)
                p = self.rng.uniform(r + 0.5, self.L - r - 0.5, size=2)
                ok = all(
                    np.linalg.norm(p - np.array([ox, oy])) > r + r_o + 0.4
                    for ox, oy, r_o in self.obstacles
                )
                if ok:
                    self.obstacles.append((float(p[0]), float(p[1]), float(r)))
                    break

        self.q = self._sample_free_point([], min_dist=0.5)
        h_start, _ = compute_h_and_grad(self.q, self.obstacles, self.r_agent, self.L)
        if h_start < 0:
            self.q = np.array([self.L / 2, self.L - 1.0], dtype=np.float64)

        self.goal = self._sample_free_point([self.q], min_dist=2.0)
        self.step_count = 0
        self.prev_dist = float(np.linalg.norm(self.q - self.goal))
        return self._obs(), {}

    def _obs(self):
        rel = self.goal - self.q
        return np.array(
            [
                self.q[0] / self.L,
                self.q[1] / self.L,
                self.goal[0] / self.L,
                self.goal[1] / self.L,
                rel[0] / self.L,
                rel[1] / self.L,
            ],
            dtype=np.float32,
        )

    def step(self, action):
        v_policy = np.clip(action, -self.v_max, self.v_max)
        q_k = self.q.copy()

        v_filtered, h_val, _activated = cbf_filter(
            v_policy, q_k, self.obstacles, self.r_agent, self.L, self.alpha
        )

        if self.use_cbf_filter:
            v_exec = v_filtered
        else:
            v_exec = v_policy

        if self.domain_rand:
            noise = self.rng.normal(0, self.dr_scale * self.v_max, size=2)
            v_exec = v_exec + noise

        self.q = self.q + v_exec * self.dt
        self.q = np.clip(self.q, self.r_agent, self.L - self.r_agent)
        self.step_count += 1

        h_new, _ = compute_h_and_grad(self.q, self.obstacles, self.r_agent, self.L)
        collision = h_new < 0
        dist_to_goal = float(np.linalg.norm(self.q - self.goal))
        reached_goal = dist_to_goal < self.goal_radius

        progress = (self.prev_dist - dist_to_goal) / (self.v_max * self.dt)
        self.prev_dist = dist_to_goal

        r_goal = 1.0 if reached_goal else 0.0
        r_collision = -1.0 if collision else 0.0
        r_progress = 0.1 * progress
        r_alive = 0.001
        r_timeout = -0.5 if self.step_count >= self.max_steps else 0.0

        reward = r_goal + r_collision + r_progress + r_alive + r_timeout

        if self.use_cbf_reward:
            r_cbf = cbf_reward(
                v_policy,
                v_filtered,
                q_k,
                self.obstacles,
                self.r_agent,
                self.L,
                alpha=self.alpha,
                sigma=self.sigma,
                weight=self.cbf_weight,
            )
            reward += r_cbf

        terminated = reached_goal or collision
        truncated = self.step_count >= self.max_steps

        info = {
            "reached_goal": reached_goal,
            "collision": collision,
            "h": h_new,
        }
        return self._obs(), reward, terminated, truncated, info

    def render_frame(self):
        return {
            "q": self.q.copy(),
            "goal": self.goal.copy(),
            "obstacles": list(self.obstacles),
        }
