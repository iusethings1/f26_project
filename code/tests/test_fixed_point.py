"""Checks for the DMFT fixed-point solver (fixed_point_sol/).

Run with:  python tests/test_fixed_point.py      (or python -m pytest tests/ -q)
Runs on CUDA when available.
"""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fixed_point_sol import ActiveSetSolver, AndersonSolver, DMFTProblem, DMFTState, NewtonKrylovSolver
from pbody_rnn.tasks import sine_wave_target

DEV = "cuda" if torch.cuda.is_available() else "cpu"
DT, T = 0.5, 10.0
N_T = round(T / DT)


def make_problem(device=DEV, **kw):
    params = dict(x0=1.0, g=2.0, gamma=0.5, p=2, dt=DT, d=1.0, beta=200.0, kappa=0.1)
    params.update(kw)
    return DMFTProblem(CI=torch.zeros(N_T, N_T), Ystar=sine_wave_target(N_T, DT, T),
                       device=device, **params)


def solve(P):
    return ActiveSetSolver(AndersonSolver(m=5, damping=0.05, tol=1e-11, max_iter=50000, verbose_every=0)).solve(P)


_SOLUTION = {}


def solution():
    if "s" not in _SOLUTION:
        P = make_problem()
        s, info = solve(P)
        assert info["status"] == "converged", info["status"]
        _SOLUTION["s"] = (P, s, info)
    return _SOLUTION["s"]


def assert_stationary(P, s):
    """s is a stationary point of S on the capped domain (autograd on P.action, written
    independently of update): dS/dLam = 0; dS/dC = 0 except at active diagonal entries
    (C_nn = d^2 is fixed there); dS/dmu_n = 0 at active n (mu_n = 0 is fixed elsewhere)."""
    C = s.C.clone().requires_grad_(True)
    Lam = s.Lam.clone().requires_grad_(True)
    mu = s.mu.clone().requires_grad_(True)
    gC, gL, gm = torch.autograd.grad(P.action(DMFTState(C, Lam, mu)), (C, Lam, mu))
    act = s.mu > 0
    pinned = (torch.diagonal(s.C) - P.d**2).abs() < 1e-12      # active or corner: C_nn fixed
    gC = gC - torch.diag(torch.diagonal(gC) * pinned)
    assert gC.abs().max() < 1e-6 * max(1.0, s.Lam.abs().max().item()), gC.abs().max()
    assert gL.abs().max() < 1e-8, gL.abs().max()
    assert (gm * act).abs().max() < 1e-8, (gm * act).abs().max()


def assert_kkt(P, s):
    diag = torch.diagonal(s.C)
    assert (s.mu >= 0).all() and s.mu[0] == 0
    assert (diag <= P.d**2 + 1e-8).all(), diag.max()
    assert (s.mu * (diag - P.d**2)).abs().max() < 1e-8


def test_stationarity_of_action():
    P, s, _ = solution()
    assert_stationary(P, s)


def test_kkt_at_solution():
    """mu >= 0, C_tt <= d^2, complementary slackness; and the cap actually binds here."""
    P, s, _ = solution()
    assert_kkt(P, s)
    assert (s.mu > 0).any(), "pick parameters where the cap is active"


def test_C_update_is_tilted_moment():
    """update().C equals -2 dlogW/dLam = <x x^T>_W at an arbitrary (C, Lam)."""
    P = make_problem()
    torch.manual_seed(0)
    X = torch.randn(N_T, N_T, dtype=P.dtype, device=P.device) / N_T
    C = X @ X.T + 0.1 * P.eye
    Lam = 0.1 * (X @ X.T)
    mu = torch.rand(N_T, dtype=P.dtype, device=P.device)
    mu[0] = 0
    P.active[:] = False                                       # inactive: update leaves C unpinned
    Lr = Lam.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(P.log_W(C, Lr, mu), Lr)
    C_new = P.update(DMFTState(C, Lam, mu)).C
    assert torch.allclose(C_new, -2 * g, atol=1e-10), (C_new + 2 * g).abs().max()


def test_beta0_is_forward_capped_dynamics():
    """At beta -> 0, initial_state() (Lam = 0, mu from the forward cap) is a fixed point, and it
    equals a direct Monte Carlo of the capped single-site recursion with eta ~ N(0, g^2 C^p)."""
    P = make_problem(beta=1e-12, device="cpu")
    s = P.initial_state()
    f = P.update(s)
    assert (f.C - s.C).abs().max() < 1e-10 and (f.mu - s.mu).abs().max() < 1e-10
    assert f.Lam.abs().max() < 1e-8 and (s.mu > 0).any()
    G, m = P.propagator(s.mu)
    K = P.g**2 * s.C**P.p
    eta = torch.distributions.MultivariateNormal(torch.zeros(N_T, dtype=P.dtype),
                                                 K + 1e-12 * P.eye).sample((200000,))
    x = torch.zeros(200000, N_T, dtype=P.dtype)          # direct recursion, not G
    x[:, 0] = P.x0
    for n in range(1, N_T):
        x[:, n] = ((1 - DT) * x[:, n - 1] + DT * eta[:, n - 1]) / (1 + DT * s.mu[n])
    assert ((x.T @ x / len(x)) - s.C).abs().max() < 0.03 * s.C.abs().max()


def test_gpu_matches_cpu():
    if not torch.cuda.is_available():
        print("  (skipped: no CUDA)")
        return
    _, s_gpu, _ = solution()
    s_cpu, info = solve(make_problem(device="cpu"))
    assert info["status"] == "converged"
    assert torch.allclose(s_gpu.C.cpu(), s_cpu.C, atol=1e-8), (s_gpu.C.cpu() - s_cpu.C).abs().max()


def newton():
    return ActiveSetSolver(NewtonKrylovSolver(tol=1e-11, max_iter=200, verbose_every=0))


def test_newton_matches_anderson():
    P, s_and, _ = solution()
    s, info = newton().solve(P)
    assert info["status"] == "converged", info["status"]
    assert_stationary(P, s)
    assert_kkt(P, s)
    assert torch.allclose(s.C, s_and.C, atol=1e-8), (s.C - s_and.C).abs().max()


def test_newton_cold_start_beta_2000():
    """Where Anderson diverges from a cold start, Newton-Krylov still converges."""
    P = make_problem(beta=2000.0)
    s, info = newton().solve(P)
    assert info["status"] == "converged", info["status"]
    assert_stationary(P, s)
    assert_kkt(P, s)


def test_masked_loss_p3_matches_sim_setup():
    """p=3 sweep setup: grid t = 0..T (n_T = 21), loss only on t > 0, x0 = d = 1."""
    n = N_T + 1
    Y = torch.zeros(n, 2)
    Y[1:] = sine_wave_target(N_T, DT, T)
    mask = torch.ones(n, dtype=torch.bool)
    mask[0] = False
    P = DMFTProblem(x0=1.0, CI=torch.zeros(n, n), Ystar=Y, g=1.5, gamma=0.6, p=3, dt=DT, d=1.0,
                    beta=2000.0, kappa=0.1, train_mask=mask, device=DEV)
    assert abs(P.lam - N_T * 2 / 2000.0) < 1e-15            # |S| = 20 trained times
    s, info = newton().solve(P)
    assert info["status"] == "converged", info["status"]
    assert_stationary(P, s)
    assert_kkt(P, s)


def test_is_valid():
    """Start and solution are valid; a non-normalisable W is not."""
    P, s, _ = solution()
    assert P.is_valid(make_problem().initial_state()) and P.is_valid(s)
    assert not P.is_valid(DMFTState(s.C, s.Lam - 1e3 * P.eye, s.mu))


def test_bad_inputs_raise():
    for bad in (dict(dt=1.2), dict(beta=0.0), dict(p=0), dict(train_mask=torch.zeros(N_T, dtype=torch.bool))):
        try:
            make_problem(**bad)
        except ValueError:
            continue
        raise AssertionError(f"no ValueError for {bad}")


def test_divergence_reported():
    """Undamped Picard at beta=2000 blows up: status 'diverged', returned state finite."""
    P = make_problem(beta=2000.0, kappa=1.0)
    P.initial_state()                                         # sets the active set
    s, info = AndersonSolver(m=0, damping=1.0, max_iter=500, verbose_every=0).solve(P)
    assert info["status"] in ("diverged", "singular"), info["status"]
    assert torch.isfinite(s.flatten()).all()


if __name__ == "__main__":
    print(f"device: {DEV}")
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")
    print("all passed")
