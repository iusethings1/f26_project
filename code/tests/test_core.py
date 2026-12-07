"""Unit checks for the p-body RNN (plan verification step 1).

Run with:  python -m pytest tests/ -q      (or just:  python tests/test_core.py)
"""

import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pbody_rnn import ModelConfig, PBodyRNN
from pbody_rnn.dynamics import project_sphere, rollout


def test_p1_matches_matrix_rnn():
    """p=1 recurrent_term equals (g/sqrt(N)) * J @ x."""
    torch.manual_seed(0)
    cfg = ModelConfig(N=16, p=1, g=1.3, activation="linear", sphere=False)
    model = PBodyRNN(cfg)
    x = torch.randn(cfg.N)
    got = model.recurrent_term(x)
    ref = (cfg.g[0] / math.sqrt(cfg.N)) * (model.Js[0] @ x)
    assert torch.allclose(got, ref, atol=1e-6), (got - ref).abs().max().item()


def test_p2_einsum_contraction():
    """p=2 recurrent_term matches an explicit scaled contraction."""
    torch.manual_seed(0)
    cfg = ModelConfig(N=8, p=2, g=1.1, activation="linear", sphere=False)
    model = PBodyRNN(cfg)
    x = torch.randn(cfg.N)
    got = model.recurrent_term(x)
    ref = (cfg.g[0] / cfg.N ** 1.0) * torch.einsum("aij,i,j->a", model.Js[0], x, x)
    assert torch.allclose(got, ref, atol=1e-6)


def test_mixture_sums_orders():
    """p=(1,3) recurrent_term equals its p=1 term plus its p=3 term."""
    torch.manual_seed(0)
    cfg = ModelConfig(N=6, p=(1, 3), g=1.2, activation="linear", sphere=False)
    model = PBodyRNN(cfg)
    x = torch.randn(cfg.N)
    got = model.recurrent_term(x)
    g1 = (cfg.g[0] / cfg.N ** 0.5) * (model.Js[0] @ x)
    g3 = (cfg.g[1] / cfg.N ** 1.5) * torch.einsum("aijk,i,j,k->a", model.Js[1], x, x, x)
    assert torch.allclose(got, g1 + g3, atol=1e-6)


def test_ball_projection_bounds_norm():
    """Ball projection keeps ||x|| <= radius across rollout steps."""
    cfg = ModelConfig(N=32, p=2, g=1.5, activation="linear", sphere=True)
    model = PBodyRNN(cfg)
    xs, _ = rollout(model, 20)
    norms = xs.norm(dim=1)
    assert (norms <= cfg.radius + 1e-4).all(), norms


def test_ball_projection_inside_untouched():
    """Points inside the ball are unchanged; points outside land on its surface."""
    radius = 2.0
    inside = torch.tensor([0.5, -1.0, 0.3])
    assert torch.equal(project_sphere(inside, radius), inside)
    outside = torch.tensor([3.0, -4.0, 0.0])
    out = project_sphere(outside, radius)
    assert abs(out.norm().item() - radius) < 1e-6
    assert torch.allclose(out / out.norm(), outside / outside.norm())


def test_readout_scaling():
    """Readout equals (1/(N*gamma)) * V^T x for linear phi."""
    cfg = ModelConfig(N=16, p=1, gamma=0.3, activation="linear", sphere=False)
    model = PBodyRNN(cfg)
    x = torch.randn(cfg.N)
    got = model.readout(x)
    ref = (model.V.t() @ x) / (cfg.N * cfg.gamma)
    assert torch.allclose(got, ref, atol=1e-6)


def test_memory_guard_raises():
    """J above mem_budget raises a clear error at construction."""
    cfg = ModelConfig(N=100, p=3, mem_budget=10**6)  # 100**4 = 1e8 > 1e6
    try:
        PBodyRNN(cfg)
    except ValueError as e:
        assert "mem_budget" in str(e)
    else:
        raise AssertionError("expected ValueError for oversized J")


def test_unconstrained_linear_p2_diverges():
    """Without the sphere, strong linear p=2 activity blows up (motivates SI.7).

    At large g the leak term cannot contain the p-body drive and the trajectory
    overflows to non-finite values. (Check non-finiteness, since a diverged
    `norm > threshold` comparison against NaN is always False.)
    """
    torch.manual_seed(1)
    cfg = ModelConfig(N=64, p=2, g=3.0, activation="linear", sphere=False)
    model = PBodyRNN(cfg)
    xs, _ = rollout(model, 80)
    diverged = (not torch.isfinite(xs[-1]).all()) or \
        xs[-1].norm().item() > 10 * xs[0].norm().item()
    assert diverged


def test_sphere_keeps_strong_p2_bounded():
    """With the ball constraint, the same strong p=2 setting stays finite and bounded."""
    torch.manual_seed(1)
    cfg = ModelConfig(N=64, p=2, g=3.0, activation="linear", sphere=True)
    model = PBodyRNN(cfg)
    xs, _ = rollout(model, 80)
    assert torch.isfinite(xs).all()
    assert xs[-1].norm().item() <= cfg.radius + 1e-3


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"\nall {len(fns)} tests passed")
