#!/usr/bin/env python
"""Time / memory scaling of the DMFT fixed-point iteration with n_T.

Example:
    python fixed_point_sol/bench.py --n-max 4096 --iters 20                  # per-iteration cost
    python fixed_point_sol/bench.py --solver newton --tol 1e-10 --iters 200  # time to solution

Sweeps n_T = 64, 128, ..., n_max at fixed T (dt = T / n_T) for each dtype, runs a
fixed number of Anderson iterations, and records time/iter, peak GPU memory,
final residual and status. With --tol > 0 each point runs to convergence (capped
at --iters), giving time-to-solution instead. CUDA OOM is caught and recorded as status 'oom'.
Writes a CSV and prints log-log slopes (expect ~3 for time, ~2 for memory).
"""

import argparse
import csv
import math
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fixed_point_sol import AndersonSolver, DMFTProblem, NewtonKrylovSolver
from pbody_rnn.tasks import sine_wave_target


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-min", type=int, default=64)
    ap.add_argument("--n-max", type=int, default=8192)
    ap.add_argument("--solver", choices=["anderson", "newton"], default="anderson")
    ap.add_argument("--iters", type=int, default=20, help="iterations (max_iter if --tol > 0)")
    ap.add_argument("--tol", type=float, default=0.0, help="0 = fixed --iters; > 0 = solve to tol")
    ap.add_argument("--dtypes", nargs="+", default=["float32", "float64"])
    ap.add_argument("--T", type=float, default=10.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None, help="CSV path (default results/dmft_fp/bench_<solver>.csv)")
    a = ap.parse_args()
    if a.out is None:
        a.out = os.path.join(os.path.dirname(__file__), "..", "results", "dmft_fp", f"bench_{a.solver}.csv")
    return a


def run_point(n_T, dtype, a):
    dt = a.T / n_T
    P = DMFTProblem(x0=0.5, CI=torch.zeros(n_T, n_T), Ystar=sine_wave_target(n_T, dt, a.T),
                    g=1.5, gamma=0.5, p=2, dt=dt, d=1.0, beta=200.0, kappa=0.1,
                    device=a.device, dtype=dtype)
    kw = dict(tol=a.tol, max_iter=a.iters, verbose_every=0)
    solver = (NewtonKrylovSolver(**kw) if a.solver == "newton"
              else AndersonSolver(m=5, damping=0.05, **kw))
    _, info = solver.solve(P)
    return info


def slope(rows, key):
    pts = [(math.log(r["n_T"]), math.log(r[key])) for r in rows if r[key]]
    if len(pts) < 2:
        return float("nan")
    mx = sum(x for x, _ in pts) / len(pts)
    my = sum(y for _, y in pts) / len(pts)
    return sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)


def main():
    a = parse_args()
    cuda = a.device.startswith("cuda")
    print(f"device: {torch.cuda.get_device_name() if cuda else 'cpu'}")
    run_point(32, torch.float64, argparse.Namespace(**{**vars(a), "iters": 3}))  # warm-up

    rows = []
    for dname in a.dtypes:
        n_T = a.n_min
        while n_T <= a.n_max:
            row = {"solver": a.solver, "dtype": dname, "n_T": n_T}
            try:
                info = run_point(n_T, getattr(torch, dname), a)
                row.update(status=info["status"], n_iter=info["n_iter"],
                           wall_time_s=info["wall_time_s"],
                           gmres_iters=info.get("gmres_iters_total"),
                           time_per_iter_s=info["time_per_iter_s"],
                           peak_mem_bytes=info["peak_mem_bytes"],
                           final_residual=info["residuals"][-1] if info["residuals"] else None)
            except torch.cuda.OutOfMemoryError:
                row.update(status="oom", n_iter=0, wall_time_s=None, gmres_iters=None,
                           time_per_iter_s=None,
                           peak_mem_bytes=None, final_residual=None)
            if cuda:
                torch.cuda.empty_cache()
            rows.append(row)
            line = f"{dname:8} n_T {n_T:6d}  {row['status']:9}  it {row['n_iter']:6d}"
            if row["status"] != "oom":
                line += (f"  {row['time_per_iter_s'] * 1e3:10.2f} ms/iter  {row['wall_time_s']:9.2f} s"
                         f"  res {row['final_residual']:.1e}")
                if row["peak_mem_bytes"] is not None:
                    line += f"  {row['peak_mem_bytes'] / 2**20:9.1f} MiB"
            print(line, flush=True)
            if row["status"] == "oom":
                break
            n_T *= 2

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"saved -> {a.out}")

    for dname in a.dtypes:
        big = [r for r in rows if r["dtype"] == dname and r["status"] != "oom" and r["n_T"] >= 512]
        print(f"{dname}: log-log slope (n_T >= 512)  time {slope(big, 'time_per_iter_s'):.2f}  "
              f"mem {slope(big, 'peak_mem_bytes'):.2f}")


if __name__ == "__main__":
    main()
