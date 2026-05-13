import numpy as np


def compute_h_and_grad(q, obstacles, r_agent, world_size):
    """
    Barrier h(q) and gradient for obstacles + square walls.
    Safe set: h >= 0.
    """
    x, y = q
    L = float(world_size)
    candidates = []

    for (px, py, r_obs) in obstacles:
        diff = q - np.array([px, py], dtype=np.float64)
        dist = np.linalg.norm(diff)
        h_obs = dist - (r_agent + r_obs)
        grad_obs = diff / (dist + 1e-8)
        candidates.append((h_obs, grad_obs))

    candidates.append((x - r_agent, np.array([1.0, 0.0])))
    candidates.append(((L - x) - r_agent, np.array([-1.0, 0.0])))
    candidates.append((y - r_agent, np.array([0.0, 1.0])))
    candidates.append(((L - y) - r_agent, np.array([0.0, -1.0])))

    h_vals = np.array([c[0] for c in candidates])
    idx = int(np.argmin(h_vals))
    h = float(h_vals[idx])
    grad = candidates[idx][1].astype(np.float64)
    return h, grad


def cbf_filter(v_policy, q, obstacles, r_agent, world_size, alpha=1.0):
    """
    min ||v - v_policy||^2  s.t.  ∇h^T v >= -alpha * h
    """
    h, grad = compute_h_and_grad(q, obstacles, r_agent, world_size)
    a = grad
    b = -alpha * h
    cbf_condition = float(np.dot(a, v_policy) - b)

    if cbf_condition >= 0:
        return v_policy.copy(), h, False

    correction = (b - np.dot(a, v_policy)) * a / (np.dot(a, a) + 1e-8)
    v_safe = v_policy + correction
    return v_safe, h, True


def cbf_reward(
    v_policy,
    v_safe_ref,
    q,
    obstacles,
    r_agent,
    world_size,
    alpha=1.0,
    sigma=0.5,
    weight=1.0,
):
    """
    Shaped CBF reward (paper-style): violation of Lie derivative + deviation from
    filtered reference velocity. `q` must be the state at which the action applies (pre-step).
    """
    h, grad = compute_h_and_grad(q, obstacles, r_agent, world_size)
    term1 = min(float(np.dot(grad, v_policy) + alpha * h), 0.0)
    diff_sq = float(np.sum((v_policy - v_safe_ref) ** 2))
    term2 = np.exp(-diff_sq / (sigma**2)) - 1.0
    return float(weight) * (term1 + term2)
