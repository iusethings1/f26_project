"""Forward-Euler integration of the p-body RNN (paper SI.5).

The update is the Euler discretisation of tau * dx/dt = -x + recurrent + input:

    x <- x + (dt / tau) * (-x + recurrent_term(x) + input_term(I_t))

with an optional projection onto the ball ||x|| <= radius after each step, i.e. the
inequality constraint C(t,t) = ||x||^2 / N <= d^2 with radius = d * sqrt(N)
(SI.7: needed to keep linear p>1 dynamics bounded).
"""

import torch


def project_sphere(x, radius):
    """Project x onto the ball ||x|| <= radius (C(t,t) <= d^2, radius = d*sqrt(N)).

    x is left unchanged inside the ball and rescaled to norm `radius` outside it.
    """
    return x * torch.clamp(radius / x.norm(), max=1.0)


def rollout(model, n_steps, x0=None, inputs=None):
    """Integrate the dynamics for `n_steps` Euler steps.

    Args:
        model: PBodyRNN.
        n_steps: number of Euler steps to take.
        x0: initial state, shape (N,). Defaults to model.initial_state().
        inputs: optional tensor of shape (n_steps, Din) giving I(t) at each step;
            None means no external drive.

    Returns:
        xs: states at steps 1..n_steps, shape (n_steps, N).
        ys: readouts at steps 1..n_steps, shape (n_steps, Dout).

    Gradients flow through the whole trajectory (BPTT) unless called under
    torch.no_grad().
    """
    cfg = model.cfg
    x = model.initial_state() if x0 is None else x0
    step = cfg.dt / cfg.tau

    xs, ys = [], []
    for t in range(n_steps):
        I_t = inputs[t] if inputs is not None else None
        dx = -x + model.recurrent_term(x) + model.input_term(I_t)
        x = x + step * dx
        if cfg.sphere:
            x = project_sphere(x, cfg.radius)
        xs.append(x)
        ys.append(model.readout(x))

    return torch.stack(xs), torch.stack(ys)
