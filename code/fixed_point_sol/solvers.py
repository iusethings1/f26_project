"""Fixed-point solvers for DMFTProblem.

`FixedPointSolver.solve` owns the loop, stopping rules, error handling and
telemetry; subclasses implement `step(z, f)` given the iterate z and residual
f = F(z) - z (both flattened).
"""

import time

import torch

from .problem import DMFTState


class FixedPointSolver:
    def __init__(self, tol=1e-10, max_iter=5000, verbose_every=100):
        self.tol, self.max_iter, self.verbose_every = tol, max_iter, verbose_every

    def reset(self):
        """Clear per-solve history (overridden by stateful methods)."""

    def step(self, z, f):
        raise NotImplementedError

    def solve(self, problem, state0=None):
        n_T, dev = problem.n_T, problem.device
        cuda = dev.type == "cuda"
        self.reset()
        if cuda:
            torch.cuda.reset_peak_memory_stats(dev)
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()

        self.F = lambda z: problem.update(DMFTState.unflatten(z, n_T)).flatten()
        self.valid = lambda z: problem.is_valid(DMFTState.unflatten(z, n_T))
        z = (state0 or problem.initial_state()).flatten()
        z_good, residuals, status = z, [], "max_iter"
        for k in range(self.max_iter):
            try:
                f = self.F(z) - z
            except torch.linalg.LinAlgError:
                status = "singular"
                break
            res = (f.norm() / z.norm().clamp(min=1.0)).item()
            if not (torch.isfinite(f).all() and res < float("inf")):
                status = "diverged"
                break
            z_good = z
            residuals.append(res)
            if self.verbose_every and k % self.verbose_every == 0:
                print(f"iter {k:6d}  residual {res:.3e}")
            if res < self.tol:
                status = "converged"
                break
            try:
                z = self.step(z, f)
            except torch.linalg.LinAlgError:
                status = "singular"
                break

        if cuda:
            torch.cuda.synchronize(dev)
        wall = time.perf_counter() - t0
        info = {
            "status": status,
            "converged": status == "converged",
            "n_iter": len(residuals),
            "residuals": residuals,
            "wall_time_s": wall,
            "time_per_iter_s": wall / max(len(residuals), 1),
            "peak_mem_bytes": torch.cuda.max_memory_allocated(dev) if cuda else None,
            "device": torch.cuda.get_device_name(dev) if cuda else "cpu",
            "dtype": str(problem.dtype),
            "n_T": n_T,
            **getattr(self, "stats", {}),       # method-specific counters
        }
        return DMFTState.unflatten(z_good, n_T), info


class AndersonSolver(FixedPointSolver):
    """Type-II Anderson acceleration with memory m and damping alpha.

    m = 0 is damped Picard iteration z <- z + alpha (F(z) - z).
    """

    def __init__(self, m=5, damping=1.0, reg=1e-10, **kw):
        super().__init__(**kw)
        self.m, self.alpha, self.reg = m, damping, reg

    def reset(self):
        self.dZ, self.dF, self.prev = [], [], None

    def step(self, z, f):
        if self.prev is not None and self.m > 0:
            z_old, f_old = self.prev
            self.dZ.append(z - z_old)
            self.dF.append(f - f_old)
            if len(self.dF) > self.m:
                self.dZ.pop(0)
                self.dF.pop(0)
        self.prev = (z, f)

        z_new = z + self.alpha * f
        if self.dF:
            dF = torch.stack(self.dF, dim=1)          # (len, k)
            dZ = torch.stack(self.dZ, dim=1)
            gram = dF.T @ dF
            gram = gram + self.reg * gram.diagonal().mean().clamp(min=1e-300) * torch.eye(
                gram.shape[0], device=z.device, dtype=z.dtype)
            coef = torch.linalg.solve(gram, dF.T @ f)
            z_new = z_new - (dZ + self.alpha * dF) @ coef
        return z_new


class NewtonKrylovSolver(FixedPointSolver):
    """Newton's method on R(z) = F(z) - z = 0, with GMRES inner solves.

    Jacobian-vector products (dF/dz) v come from forward-mode autograd
    (torch.func.jvp), so no Jacobian is formed: memory is ~(gmres_iters + few)
    state vectors. Each Newton step is followed by a backtracking line search on
    ||R|| that also rejects trial points outside problem.is_valid. F is smooth for a fixed active
    set; ActiveSetSolver changes the active set between Newton solves.
    """

    def __init__(self, gmres_iters=30, gmres_tol=1e-4, max_backtracks=8, **kw):
        super().__init__(**kw)
        self.gmres_iters, self.gmres_tol, self.max_backtracks = gmres_iters, gmres_tol, max_backtracks

    def reset(self):
        self.stats = {"gmres_iters_total": 0, "backtracks_total": 0, "invalid_trials_total": 0}

    def _gmres(self, matvec, b):
        """Solve A x = b from x0 = 0 by GMRES (CGS2 Arnoldi, no restart)."""
        k_max = self.gmres_iters
        beta = b.norm()
        V = torch.empty(k_max + 1, b.numel(), device=b.device, dtype=b.dtype)
        H = torch.zeros(k_max + 1, k_max, dtype=torch.float64)       # small, on CPU
        V[0] = b / beta
        e1 = torch.zeros(k_max + 1, dtype=torch.float64)
        e1[0] = beta.item()
        y = None
        for j in range(k_max):
            w = matvec(V[j])
            h = V[:j + 1] @ w
            w = w - V[:j + 1].T @ h
            h2 = V[:j + 1] @ w                      # re-orthogonalise once (CGS2)
            w = w - V[:j + 1].T @ h2
            hn = w.norm()
            H[:j + 1, j] = (h + h2).double().cpu()
            H[j + 1, j] = hn.item()
            y = torch.linalg.lstsq(H[:j + 2, :j + 1], e1[:j + 2, None]).solution[:, 0]
            res = (H[:j + 2, :j + 1] @ y - e1[:j + 2]).norm().item()
            self.stats["gmres_iters_total"] += 1
            if res <= self.gmres_tol * e1[0] or H[j + 1, j] <= 1e-14 * e1[0]:
                break
            V[j + 1] = w / hn
        return V[:y.numel()].T @ y.to(b.device, b.dtype)

    def step(self, z, f):
        matvec = lambda v: torch.func.jvp(self.F, (z,), (v,))[1] - v
        dz = self._gmres(matvec, -f)
        r0, t = f.norm(), 1.0
        for _ in range(self.max_backtracks):
            z_try = z + t * dz
            if self.valid(z_try):
                r = (self.F(z_try) - z_try).norm()
                if torch.isfinite(r) and r <= (1 - 1e-4 * t) * r0:
                    break
            else:
                self.stats["invalid_trials_total"] += 1
            t *= 0.5
            self.stats["backtracks_total"] += 1
        return z + t * dz


class DenseNewtonSolver(FixedPointSolver):
    """Exact Newton on R(z) = F(z) - z = 0: the full Jacobian dF/dz from forward-mode autograd
    (torch.func.jacfwd), a dense solve, and the same backtracking line search as
    NewtonKrylovSolver. For n_T ~ 21 (z has ~900 entries) this is much faster per iteration
    than Newton-Krylov and converges quadratically where Newton-Krylov's inexact steps stall."""

    def __init__(self, max_backtracks=12, **kw):
        super().__init__(**kw)
        self.max_backtracks = max_backtracks

    def reset(self):
        self.stats = {"backtracks_total": 0, "invalid_trials_total": 0}

    def step(self, z, f):
        J = torch.func.jacfwd(self.F)(z) - torch.eye(z.numel(), device=z.device, dtype=z.dtype)
        dz = torch.linalg.solve(J, -f)
        r0, t = f.norm(), 1.0
        for _ in range(self.max_backtracks):
            z_try = z + t * dz
            if self.valid(z_try):
                r = (self.F(z_try) - z_try).norm()
                if torch.isfinite(r) and r <= (1 - 1e-4 * t) * r0:
                    break
            else:
                self.stats["invalid_trials_total"] += 1
            t *= 0.5
            self.stats["backtracks_total"] += 1
        return z + t * dz


class ActiveSetSolver:
    """Primal-dual active-set loop around an inner solver (same solve(problem, state0) interface).

    The inner solver converges with problem.active (and problem.corner) fixed. Then times where
    mu < 0 leave the active set (the cap would have to push outward), times where
    C(t_n, t_n) > d^2 join it (the cap is violated), and the inner solve is repeated until
    nothing changes. A time that flips back and forth has no stationary point on either piece of
    the domain; it is made a corner (mu = 0 and C(t_n, t_n) = d^2, see problem.py) and stays one.
    The starting set is active0 if given, else mu > 0 of state0 (default state0:
    problem.initial_state(), the beta -> 0 solution).
    info["corner_times"] lists the corner indices.
    """

    def __init__(self, inner, max_outer=30, cap_tol=1e-9):
        self.inner, self.max_outer, self.cap_tol = inner, max_outer, cap_tol

    def solve(self, problem, state0=None, active0=None):
        s = state0 if state0 is not None else problem.initial_state()
        problem.active = s.mu > 0 if active0 is None else active0.clone()
        problem.corner = torch.zeros_like(problem.active)
        flips = torch.zeros(problem.n_T, dtype=torch.long, device=problem.device)
        n_outer, n_iter, wall = 0, 0, 0.0
        for n_outer in range(1, self.max_outer + 1):
            s, info = self.inner.solve(problem, s)
            n_iter, wall = n_iter + info["n_iter"], wall + info["wall_time_s"]
            if info["status"] != "converged":
                break
            act, cor = problem.active, problem.corner
            drop = act & (s.mu < 0)
            add = ~act & ~cor & (torch.diagonal(s.C) > problem.d**2 * (1 + self.cap_tol))
            add[0] = False
            if not (drop.any() or add.any()):
                break
            flips += (drop | add).long()
            new_corner = (drop | add) & (flips >= 2)
            problem.corner = cor | new_corner
            problem.active = ((act & ~drop) | add) & ~problem.corner
            s.mu = torch.where(problem.active, s.mu.clamp(min=0), torch.zeros_like(s.mu))
        else:
            info["status"] = "active_set_not_settled"
        info.update(n_iter=n_iter, wall_time_s=wall, n_outer=n_outer, converged=info["status"] == "converged",
                    corner_times=problem.corner.nonzero().flatten().tolist())
        return s, info
