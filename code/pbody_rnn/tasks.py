"""Target signals the RNN is trained to autonomously generate.

Currently just the sine-wave temporal-generalization task (paper SI.5).
"""

import math

import torch


def sine_wave_target(n_steps, dt, T):
    """Two-dimensional sinusoid y*(t) = [cos(2*pi*t/T), sin(2*pi*t/T)].

    Returns a tensor of shape (n_steps, 2) sampled at t = dt, 2*dt, ..., n_steps*dt
    (aligned with the states returned by dynamics.rollout, which start at step 1).
    """
    t = torch.arange(1, n_steps + 1, dtype=torch.float32) * dt
    w = 2 * math.pi / T
    return torch.stack([torch.cos(w * t), torch.sin(w * t)], dim=1)


TASKS = {
    "sine": sine_wave_target,
}
