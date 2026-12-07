#!/usr/bin/env python
"""DMFT fixed points over the (g, gamma) grid of the simulated sine-task sweeps.

Example (all 20 points of the p=3 sweep, as run by scripts/dmft_sweep_p3.sbatch):
    python fixed_point_sol/sweep.py --p 3 --out-dir results/dmft_sweep_p3

The grid comes from scripts/sweep_sine.py (single source of truth), and the setup
matches the simulations: Euler grid t = 0, dt, ..., T (n_T = T/dt + 1), x(0) = x0
for every neuron, readout loss only on t > 0, cap radius d, gamma = 0 run at
--gamma0-eps. Each point is solved by Newton-Krylov from a cold start. If that
fails, it is retried by gamma-continuation: warm-started Newton solves from the
last converged gamma of the same g row up to the target in steps <= --gamma-step
(the grid runs gamma upward within each g row). `method` records which one is kept.

Outputs: one .pt per point (state + info) and summary.csv, written row by row so
a timed-out job keeps what it finished. Branch check: the equations also have a
low-activity fixed point (C decays, cap never active). `action` is S (larger S
dominates as N -> inf); `check` = 1 flags a point that did not converge or whose
cap is inactive at all t > 0, i.e. a possible low-branch solution.
"""

import argparse
import csv
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from fixed_point_sol import DMFTProblem, NewtonKrylovSolver
from pbody_rnn.tasks import sine_wave_target
from sweep_sine import N_POINTS, grid_point

FIELDS = ["index", "p", "g", "gamma_req", "gamma_eff", "method", "status", "n_iter", "residual",
          "action", "cap_active_times", "max_Ctt", "C_TT", "check", "wall_time_s", "device"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p", type=int, default=3)
    ap.add_argument("--index", type=int, nargs="+", default=None, help="grid indices (default: all)")
    ap.add_argument("--x0", type=float, default=1.0, help="sims: x(0) = 1 for every neuron")
    ap.add_argument("--d", type=float, default=1.0, help="sims: ball radius sqrt(N) -> d = 1")
    ap.add_argument("--dt", type=float, default=0.5)
    ap.add_argument("--T", type=float, default=10.0)
    ap.add_argument("--beta", type=float, default=2000.0)
    ap.add_argument("--gamma0-eps", dest="gamma0_eps", type=float, default=1e-3)
    ap.add_argument("--tol", type=float, default=1e-10)
    ap.add_argument("--max-iter", type=int, default=200)
    ap.add_argument("--gamma-step", dest="gamma_step", type=float, default=0.05,
                    help="largest gamma increment in the continuation fallback")
    ap.add_argument("--device", default="cpu", help="n_T ~ 20: the CPU is faster than a GPU")
    ap.add_argument("--out-dir", default=os.path.join(os.path.dirname(__file__), "..", "results",
                                                      "dmft_sweep_p3"))
    return ap.parse_args()


def make_problem(g, gamma, a):
    n_train = round(a.T / a.dt)
    n_T = n_train + 1                                   # t = 0, dt, ..., T
    Y = torch.zeros(n_T, 2)
    Y[1:] = sine_wave_target(n_train, a.dt, a.T)        # sims: y*(t) at t = dt .. T
    mask = torch.ones(n_T, dtype=torch.bool)
    mask[0] = False                                     # x(0) is not in the loss
    return DMFTProblem(x0=a.x0, CI=torch.zeros(n_T, n_T), Ystar=Y, g=g, gamma=gamma, p=a.p,
                       dt=a.dt, d=a.d, beta=a.beta, kappa=0.1, train_mask=mask, device=a.device)


def continuation(g, gamma, start, a):
    """Warm-started solves from (gamma0, state0) = start up to gamma; stops at the first failure.
    Returns (problem, state, info) of the last solve; n_iter and wall time are summed over steps."""
    gamma0, s = start
    n_steps = max(1, math.ceil((gamma - gamma0) / a.gamma_step - 1e-9))
    n_iter = wall = 0
    for k in range(1, n_steps + 1):
        P = make_problem(g, gamma0 + (gamma - gamma0) * k / n_steps, a)
        s, info = NewtonKrylovSolver(tol=a.tol, max_iter=a.max_iter, verbose_every=0).solve(P, s)
        n_iter, wall = n_iter + info["n_iter"], wall + info["wall_time_s"]
        if info["status"] != "converged":
            break
    info["n_iter"], info["wall_time_s"] = n_iter, wall
    return P, s, info


def main():
    a = parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    summary = os.path.join(a.out_dir, "summary.csv")
    indices = a.index if a.index is not None else range(N_POINTS)
    last_ok = {}                                        # g -> (gamma, state) of the last converged point

    with open(summary, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for i in indices:
            g, gamma_req = grid_point(i)
            gamma = gamma_req if gamma_req > 0 else a.gamma0_eps
            P = make_problem(g, gamma, a)
            s, info = NewtonKrylovSolver(tol=a.tol, max_iter=a.max_iter, verbose_every=0).solve(P)
            method = "cold"
            if info["status"] != "converged" and g in last_ok and last_ok[g][0] < gamma:
                P2, s2, info2 = continuation(g, gamma, last_ok[g], a)
                if info2["status"] == "converged":
                    P, s, info, method = P2, s2, info2, "continuation"
            if info["status"] == "converged":
                last_ok[g] = (gamma, s)

            active = int((s.mu[1:] > 0).sum())
            diag = torch.diagonal(s.C)
            row = dict(index=i, p=a.p, g=g, gamma_req=gamma_req, gamma_eff=gamma, method=method,
                       status=info["status"], n_iter=info["n_iter"],
                       residual=f"{info['residuals'][-1]:.3e}" if info["residuals"] else "",
                       action=f"{P.action(s).item():.6f}", cap_active_times=active,
                       max_Ctt=f"{diag.max().item():.4f}", C_TT=f"{diag[-1].item():.4f}",
                       check=int(info["status"] != "converged" or active == 0),
                       wall_time_s=f"{info['wall_time_s']:.2f}", device=info["device"])
            w.writerow(row)
            fh.flush()
            print("  ".join(f"{k}={row[k]}" for k in ("index", "g", "gamma_req", "method", "status", "n_iter",
                                                      "action", "cap_active_times", "check")), flush=True)

            tag = f"p{a.p}_g{g}_gamma{gamma_req}_dt{a.dt}_beta{a.beta}"
            torch.save({"C": s.C.cpu(), "Lam": s.Lam.cpu(), "mu": s.mu.cpu(), "args": vars(a),
                        "g": g, "gamma": gamma, "info": info, "action": float(row["action"])},
                       os.path.join(a.out_dir, f"dmft_{tag}.pt"))
    print(f"summary -> {summary}")


if __name__ == "__main__":
    main()
