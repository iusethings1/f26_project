#!/usr/bin/env python
"""Re-solve failed points of a sweep.py run with longer, warm-started solves.

Example:
    python fixed_point_sol/fix_points.py --dir "results/dmft_sweep_p=4/big_beta" --g 1.5 1.1

For each requested g (in the order given), each gamma of its row, ascending:
  * "gamma": continuation from the last point fixed in this pass in the same row, else "cold";
  * if that fails, "g-down": continuation down from the nearest good point at larger g, same gamma.
Every Newton solve gets --max-iter (default 2000). A good result replaces the .pt and its
summary.csv row (method=manual-continuation); otherwise the original is kept. Originals of
the touched g rows are copied to <dir>_orig_g<...> first.
"""

import argparse
import csv
import os
import shutil
import sys
import types

import torch

sys.path.insert(0, os.path.dirname(__file__))
from sweep import ActiveSetSolver, DenseNewtonSolver, continuation, is_good, make_problem, min_eig
from fixed_point_sol import DMFTState  # noqa: E402 (path set by sweep)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--g", type=float, nargs="+", required=True)
    ap.add_argument("--gamma", type=float, nargs="+", default=None,
                    help="only re-solve these gammas (default: all); good points below seed the gamma continuation")
    ap.add_argument("--backup", default=None, help="originals dir (default: <dir>_orig_g<...>)")
    ap.add_argument("--max-iter", dest="max_iter", type=int, default=2000)
    o = ap.parse_args()

    summary = os.path.join(o.dir, "summary.csv")
    with open(summary) as fh:
        rows = list(csv.DictReader(fh))
    fields = list(rows[0])

    def path(r):
        return os.path.join(o.dir, f"dmft_p{r['p']}_g{r['g']}_gamma{r['gamma_req']}_dt{a.dt}_beta{a.beta}.pt")

    first = next(f for f in sorted(os.listdir(o.dir)) if f.endswith(".pt"))
    a = types.SimpleNamespace(**torch.load(os.path.join(o.dir, first), weights_only=False)["args"])
    a.max_iter = o.max_iter

    backup = o.backup or o.dir + "_orig_" + "_".join(f"g{g}" for g in sorted(o.g))
    os.makedirs(backup, exist_ok=True)
    for f in [summary] + [path(r) for r in rows if float(r["g"]) in o.g]:
        if not os.path.exists(os.path.join(backup, os.path.basename(f))):   # never clobber originals
            shutil.copy(f, backup)

    def state(r):
        d = torch.load(path(r), weights_only=False)
        return DMFTState(d["C"], d["Lam"], d["mu"])

    for g in o.g:
        last = None                                        # (gamma, state) of last point fixed in this row
        for r in sorted((r for r in rows if float(r["g"]) == g), key=lambda r: float(r["gamma_req"])):
            gamma = float(r["gamma_eff"])
            if o.gamma is not None and float(r["gamma_req"]) not in o.gamma:
                if r["check"] == "0":
                    last = (gamma, state(r))
                continue
            tries = []
            if last is not None:
                tries.append(("gamma", lambda: continuation(g, gamma, last, a)))
            else:
                tries.append(("cold", lambda: (lambda P: (P,) + ActiveSetSolver(DenseNewtonSolver(
                    tol=a.tol, max_iter=a.max_iter, verbose_every=0)).solve(P))(make_problem(g, gamma, a))))
            above = sorted((x for x in rows if x["gamma_req"] == r["gamma_req"] and float(x["g"]) > g
                            and x["check"] == "0"), key=lambda x: float(x["g"]))
            if above:
                tries.append(("g-down", lambda: continuation(g, gamma, (float(above[0]["g"]), state(above[0])),
                                                             a, along="g")))
            fixed = False
            for name, run in tries:
                P, s, info = run()
                good = is_good(s, info)
                print(f"p={a.p} g={g} gamma={r['gamma_req']} via {name}: {info['status']} "
                      f"n_iter={info['n_iter']} good={good}", flush=True)
                if good:
                    fixed = True
                    break
            if not fixed:
                print("  -> still unsolved, keeping original", flush=True)
                continue
            last = (gamma, s)
            active = int((s.mu[1:] > 0).sum())
            diag = torch.diagonal(s.C)
            r.update(method="manual-continuation", status=info["status"], n_iter=info["n_iter"],
                     residual=f"{info['residuals'][-1]:.3e}", action=f"{P.action(s).item():.6f}",
                     cap_active_times=active, max_Ctt=f"{diag.max().item():.4f}",
                     C_TT=f"{diag[-1].item():.4f}", min_eig_C=f"{min_eig(s):.3e}", check=int(active == 0),
                     wall_time_s=f"{info['wall_time_s']:.2f}", device=info["device"])
            torch.save({"C": s.C.cpu(), "Lam": s.Lam.cpu(), "mu": s.mu.cpu(), "args": vars(a),
                        "g": g, "gamma": gamma, "info": info, "action": float(r["action"])}, path(r))
            with open(summary, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fields)
                w.writeheader(), w.writerows(rows)
    print(f"done {o.dir}")


if __name__ == "__main__":
    main()
