"""Training the p-body RNN to generate a target (paper Eq. 3-4).

`train_langevin` is the primary method: Euler-Maruyama on the Gibbs energy, whose
stationary distribution is P(Theta) ~ exp(-beta * E). `train_gd` (Adam) is only a
feasibility fallback -- it converges to a single optimizer-biased minimiser, not a
Gibbs sample, so its statistics need not match the DMFT.
"""

import math

import torch

from .dynamics import rollout


def energy(model, target, inputs=None):
    """Energy E(Theta) of Eq. 3: scaled MSE data term + (1/2beta) ridge.

    The ridge term is added by the training loop (it owns beta), so this returns
    only the data term plus the un-scaled squared-norm of the parameters.

    Returns (data_term, param_sq_norm).
    """
    cfg = model.cfg
    n_steps = target.shape[0]
    _, ys = rollout(model, n_steps, inputs=inputs)

    # (N*gamma^2 / (2*Dout*T)) * integral (y - y*)^2 dt, with the integral as a
    # Riemann sum (dt per step). The N*gamma^2 prefactor is the paper's mu-P scaling.
    sq = ((ys - target) ** 2).sum(dim=1)            # per-step squared error, shape (n_steps,)
    integral = sq.sum() * cfg.dt
    data_term = (cfg.N * cfg.gamma ** 2) / (2 * cfg.Dout * cfg.T) * integral

    param_sq = sum((pr ** 2).sum() for pr in model.parameters())
    return data_term, param_sq


def mse(model, target, inputs=None):
    """Plain mean-squared error for monitoring (not the training objective)."""
    n_steps = target.shape[0]
    with torch.no_grad():
        _, ys = rollout(model, n_steps, inputs=inputs)
        return ((ys - target) ** 2).mean().item()


def _grad_clip(model, grad_clip):
    if grad_clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)


def train_langevin(model, target, tcfg, inputs=None):
    """Langevin gradient flow (Eq. 4): Theta -= lr*grad(E); Theta += sqrt(2*lr/beta)*z.

    The ridge term (1/2beta)||Theta||^2 and the injected noise both derive from the
    single beta, so the chain samples the correct Gibbs distribution. Plain
    Euler-Maruyama is used (not Adam): a diagonal preconditioner would distort the
    stationary distribution and break detailed balance.

    Returns a history dict with per-log-step MSE and energy.
    """
    lr, beta = tcfg.lr, tcfg.beta
    noise_scale = math.sqrt(2 * lr / beta)
    history = {"iter": [], "mse": [], "energy": []}

    for it in range(tcfg.iters):
        model.zero_grad(set_to_none=True)
        data_term, param_sq = energy(model, target, inputs)
        E = data_term + param_sq / (2 * beta)   # full Gibbs energy, Eq. 3
        E.backward()
        _grad_clip(model, tcfg.grad_clip)

        with torch.no_grad():
            for pr in model.parameters():
                pr -= lr * pr.grad
                pr += noise_scale * torch.randn_like(pr)

        if it % tcfg.log_every == 0 or it == tcfg.iters - 1:
            m = mse(model, target, inputs)
            history["iter"].append(it)
            history["mse"].append(m)
            history["energy"].append(E.item())
            print(f"[langevin] iter {it:6d}  mse {m:.4e}  E {E.item():.4e}")

    return history


def train_gd(model, target, tcfg, inputs=None):
    """Adam feasibility fallback. Minimises the data term + ridge, no noise.

    Not a Gibbs sampler -- use only to check the task is fittable at all.
    """
    opt = torch.optim.Adam(model.parameters(), lr=tcfg.lr)
    history = {"iter": [], "mse": [], "energy": []}

    for it in range(tcfg.iters):
        opt.zero_grad(set_to_none=True)
        data_term, param_sq = energy(model, target, inputs)
        E = data_term + param_sq / (2 * tcfg.beta)
        E.backward()
        _grad_clip(model, tcfg.grad_clip)
        opt.step()

        if it % tcfg.log_every == 0 or it == tcfg.iters - 1:
            m = mse(model, target, inputs)
            history["iter"].append(it)
            history["mse"].append(m)
            history["energy"].append(E.item())
            print(f"[gd] iter {it:6d}  mse {m:.4e}  E {E.item():.4e}")

    return history


def train(model, target, tcfg, inputs=None):
    """Dispatch to the configured training method."""
    if tcfg.method == "langevin":
        return train_langevin(model, target, tcfg, inputs)
    if tcfg.method == "gd":
        return train_gd(model, target, tcfg, inputs)
    raise ValueError(f"unknown training method {tcfg.method!r}")
