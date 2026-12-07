#!/usr/bin/env python
"""Solve the linear p-body DMFT fixed point on the sine task.

Example:
    python fixed_point_sol/run.py --p 2 --g 1.5 --gamma 0.5 --dt 0.1 --device cuda

C^I = 0 (the sine task has no input). Note x0 = 0 then gives the trivial exact
fixed point C = 0 (nothing ever drives the dynamics), so keep x0 != 0.
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fixed_point_sol import AndersonSolver, DMFTProblem, NewtonKrylovSolver
from pbody_rnn.tasks import sine_wave_target


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--x0", type=float, default=0.5)
    ap.add_argument("--g", type=float, default=1.5)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--p", type=int, default=2)
    ap.add_argument("--dt", type=float, default=0.5)
    ap.add_argument("--T", type=float, default=10.0, help="window length; n_T = round(T/dt)")
    ap.add_argument("--d", type=float, default=1.0, help="spherical cap C(t,t) <= d^2")
    ap.add_argument("--beta", type=float, default=200.0,
                    help="ridge beta; at n_T=20 anderson diverges from a cold start at ~2000, newton does not")
    ap.add_argument("--solver", choices=["anderson", "newton"], default="anderson")
    ap.add_argument("--anderson-m", type=int, default=5)
    ap.add_argument("--damping", type=float, default=0.05)
    ap.add_argument("--gmres-iters", type=int, default=30)
    ap.add_argument("--gmres-tol", type=float, default=1e-4)
    ap.add_argument("--tol", type=float, default=1e-10)
    ap.add_argument("--max-iter", type=int, default=50000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "..", "results", "dmft_fp"))
    return ap.parse_args()


def main():
    a = parse_args()
    dtype = getattr(torch, a.dtype)
    n_T = round(a.T / a.dt)
    Ystar = sine_wave_target(n_T, a.dt, a.T)

    problem = DMFTProblem(x0=a.x0, CI=torch.zeros(n_T, n_T), Ystar=Ystar, g=a.g, gamma=a.gamma,
                          p=a.p, dt=a.dt, d=a.d, beta=a.beta, device=a.device, dtype=dtype)
    if a.solver == "newton":
        solver = NewtonKrylovSolver(gmres_iters=a.gmres_iters, gmres_tol=a.gmres_tol, tol=a.tol,
                                    max_iter=min(a.max_iter, 500), verbose_every=1)
    else:
        solver = AndersonSolver(m=a.anderson_m, damping=a.damping, tol=a.tol, max_iter=a.max_iter)
    state, info = solver.solve(problem)

    diag = torch.diagonal(state.C)
    print(f"status={info['status']} iters={info['n_iter']} residual={info['residuals'][-1]:.3e} "
          f"time={info['wall_time_s']:.2f}s device={info['device']}")
    print(f"max C(t,t)={diag.max().item():.4f} (d^2={a.d**2})  "
          f"active cap at {(state.mu > 0).sum().item()}/{n_T} times")

    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, f"dmft_fp_{a.solver}_p{a.p}_g{a.g}_gamma{a.gamma}_dt{a.dt}_beta{a.beta}_{a.dtype}.pt")
    torch.save({"C": state.C.cpu(), "Lam": state.Lam.cpu(), "mu": state.mu.cpu(),
                "args": vars(a), "info": info}, out)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
