#!/usr/bin/env python
"""DMFT fixed points over the (g, gamma) grid of the simulated sine-task sweeps.

Example (all 20 points of the p=3 sweep, as run by scripts/dmft_sweep_p3.sbatch):
    python fixed_point_sol/sweep.py --p 3 --out-dir results/dmft_sweep_p3

The grid comes from scripts/sweep_sine.py (single source of truth), and the setup
matches the simulations: Euler grid t = 0, dt, ..., T (n_T = T/dt + 1), x(0) = x0
for every neuron, readout loss only on t > 0, cap radius d, gamma = 0 run at
--gamma0-eps. Each point is solved by Newton-Krylov inside the active-set loop
(solvers.ActiveSetSolver), with exact dense Newton steps (solvers.DenseNewtonSolver). At beta <= 1 the first solve starts cold from the beta -> 0
solution; at beta > 1 the first solve is a beta-continuation: warm-started solves along a
geometric beta ladder from 1e-3 up to --beta, starting from the beta -> 0 solution (cold
Newton at beta = 2000 usually fails). If that fails, the fallbacks are tried in order
until one succeeds:
  0. (only when the first solve was the beta-continuation) "boundary": Newton from C = d^2 I with
     the cap active at every t > 0 (reaches the active branch when the beta -> 0 activity decays),
     then cold Newton from the beta -> 0 solution;
  1. gamma-continuation: warm-started Newton solves from the last good gamma of the
     same g row up to the target in steps <= --gamma-step (gamma runs upward in a row);
  2. g-continuation: the same from the last good g at this gamma, steps <= --g-step;
  3. damped Anderson (m=5, damping 0.05) from a cold start, up to --anderson-iter.
A solve only counts as good if it converged AND C is PSD (min eigenvalue >
-PSD_TOL * max C(t,t)): Newton can converge to an indefinite C, which is not a
correlation matrix. `method` records which solve is kept.

Outputs: one .pt per point (state + info) and summary.csv, written row by row so
a timed-out job keeps what it finished. Branch check: the equations also have a
low-activity fixed point (C decays, cap never active). `action` is S (larger S
dominates as N -> inf); `check` = 1 flags a point that did not converge or whose
cap is inactive at all t > 0, i.e. a possible low-branch solution, or whose C is not PSD.
"""

import argparse
import csv
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))

from fixed_point_sol import ActiveSetSolver, AndersonSolver, DenseNewtonSolver, DMFTProblem
from pbody_rnn.tasks import sine_wave_target
from sweep_sine import G_VALUES, GAMMA_VALUES

FIELDS = ["index", "p", "g", "gamma_req", "gamma_eff", "method", "status", "n_iter", "residual",
          "action", "cap_active_times", "max_Ctt", "C_TT", "min_eig_C", "check", "wall_time_s", "device"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--p", type=int, default=3)
    ap.add_argument("--g-values", dest="g_values", type=float, nargs="+", default=G_VALUES)
    ap.add_argument("--gamma-values", dest="gamma_values", type=float, nargs="+", default=GAMMA_VALUES,
                    help="keep increasing: the continuation fallback runs gamma upward within a g row")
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
    ap.add_argument("--g-step", dest="g_step", type=float, default=0.1,
                    help="largest g increment in the g-continuation fallback")
    ap.add_argument("--anderson-iter", dest="anderson_iter", type=int, default=20000)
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


PSD_TOL = 1e-6


def min_eig(s):
    return torch.linalg.eigvalsh(s.C).min().item()


def is_good(s, info):
    """Converged and C is a valid (PSD) correlation matrix."""
    return info["status"] == "converged" and min_eig(s) > -PSD_TOL * torch.diagonal(s.C).max().item()


def continuation(g, gamma, start, a, along="gamma"):
    """Warm-started solves from (v0, state0) = start up to the target value of `along`
    ("gamma" or "g"), the other parameter held fixed; stops at the first bad solve.
    Returns (problem, state, info) of the last solve; n_iter and wall time are summed over steps."""
    v0, s = start
    v1, step = (gamma, a.gamma_step) if along == "gamma" else (g, a.g_step)
    n_steps = max(1, math.ceil(abs(v1 - v0) / step - 1e-9))     # abs: g-down continuation runs downward
    n_iter = wall = 0
    for k in range(1, n_steps + 1):
        v = v0 + (v1 - v0) * k / n_steps
        P = make_problem(g, v, a) if along == "gamma" else make_problem(v, gamma, a)
        s, info = ActiveSetSolver(DenseNewtonSolver(tol=a.tol, max_iter=a.max_iter, verbose_every=0)).solve(P, s)
        n_iter, wall = n_iter + info["n_iter"], wall + info["wall_time_s"]
        if not is_good(s, info):
            break
    info["n_iter"], info["wall_time_s"] = n_iter, wall
    return P, s, info


def boundary_solve(g, gamma, a):
    """Solve from DMFTProblem.boundary_state() (C = d^2 I, cap active at every t > 0)."""
    P = make_problem(g, gamma, a)
    s0 = P.boundary_state()
    s, info = ActiveSetSolver(DenseNewtonSolver(tol=a.tol, max_iter=a.max_iter, verbose_every=0)).solve(
        P, s0, active0=P.active)
    return P, s, info


def beta_continuation(g, gamma, a, beta0=1e-3):
    """Warm-started solves from the beta -> 0 solution at beta0 up to a.beta on a geometric
    ladder (ratio grows after a success, shrinks after a failure). Returns (problem, state, info)
    at a.beta, or of the last good beta with status 'continuation_stalled' if it never got there."""
    at = lambda b: make_problem(g, gamma, argparse.Namespace(**{**vars(a), "beta": b}))
    P = at(beta0)
    s = P.initial_state()
    b, ratio, n_iter, wall, info = beta0, 2.0, 0, 0.0, {"status": "not_started"}
    while b < a.beta and ratio > 1.01:
        b_try = min(a.beta, b * ratio)
        P_try = at(b_try)
        s_try, info = ActiveSetSolver(DenseNewtonSolver(tol=a.tol, max_iter=a.max_iter, verbose_every=0)).solve(P_try, s)
        n_iter, wall = n_iter + info["n_iter"], wall + info["wall_time_s"]
        if is_good(s_try, info):
            P, s, b, ratio = P_try, s_try, b_try, min(ratio * 1.5, 4.0)
        else:
            ratio = math.sqrt(ratio)
    if b < a.beta:
        info = dict(info, status="continuation_stalled", residuals=info.get("residuals", []))
    info["n_iter"], info["wall_time_s"] = n_iter, wall
    return P, s, info


def main():
    a = parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    summary = os.path.join(a.out_dir, "summary.csv")
    grid = [(g, gm) for g in a.g_values for gm in a.gamma_values]    # row-major over (g, gamma)
    indices = a.index if a.index is not None else range(len(grid))
    last_ok = {}                                        # g -> (gamma, state) of the last good point
    last_ok_g = {}                                      # gamma -> (g, state) of the last good point

    with open(summary, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for i in indices:
            g, gamma_req = grid[i]
            gamma = gamma_req if gamma_req > 0 else a.gamma0_eps
            P = make_problem(g, gamma, a)
            if a.beta > 1:
                P, s, info = beta_continuation(g, gamma, a)
                method = "beta-continuation"
                fallbacks = [("boundary", lambda: boundary_solve(g, gamma, a)),
                             ("cold", lambda: (lambda Pc: (Pc,) + ActiveSetSolver(DenseNewtonSolver(
                                 tol=a.tol, max_iter=a.max_iter, verbose_every=0)).solve(Pc))(make_problem(g, gamma, a)))]
            else:
                s, info = ActiveSetSolver(DenseNewtonSolver(tol=a.tol, max_iter=a.max_iter, verbose_every=0)).solve(P)
                method = "cold"
                fallbacks = []
            if g in last_ok and last_ok[g][0] < gamma:
                fallbacks.append(("continuation", lambda: continuation(g, gamma, last_ok[g], a)))
            if gamma in last_ok_g and last_ok_g[gamma][0] < g:
                fallbacks.append(("g-continuation",
                                  lambda: continuation(g, gamma, last_ok_g[gamma], a, along="g")))
            fallbacks.append(("anderson", lambda: (lambda Pa: (Pa,) + ActiveSetSolver(AndersonSolver(
                m=5, damping=0.05, tol=a.tol, max_iter=a.anderson_iter, verbose_every=0)).solve(Pa))(
                make_problem(g, gamma, a))))
            for name, run in fallbacks:
                if is_good(s, info):
                    break
                P2, s2, info2 = run()
                if is_good(s2, info2):
                    P, s, info, method = P2, s2, info2, name
            good = is_good(s, info)
            if good:
                last_ok[g] = (gamma, s)
                last_ok_g[gamma] = (g, s)

            active = int((s.mu[1:] > 0).sum())
            diag = torch.diagonal(s.C)
            row = dict(index=i, p=a.p, g=g, gamma_req=gamma_req, gamma_eff=gamma, method=method,
                       status=info["status"], n_iter=info["n_iter"],
                       residual=f"{info['residuals'][-1]:.3e}" if info["residuals"] else "",
                       action=f"{P.action(s).item():.6f}", cap_active_times=active,
                       max_Ctt=f"{diag.max().item():.4f}", C_TT=f"{diag[-1].item():.4f}",
                       min_eig_C=f"{min_eig(s):.3e}", check=int(not good or active == 0),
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
