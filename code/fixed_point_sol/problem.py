"""The linear p-body DMFT as a fixed-point problem z = F(z), z = (C, Lam, mu).

Implements the boxed equations of paper/dmft_eqs/dmft_eqs.tex, written in the real
variable Lam = -i dt^2 Chat, with two choices made for the numerics:
  * finite-beta ridge: C^{-1} -> (C + lam I)^{-1}, lam = n_T * D_out / beta
    (the exact pre-limit form; avoids singular C when x0 = 0);
  * inequality cap C(t,t) <= d^2 via projected dual ascent on mu, whose fixed
    points are exactly the KKT conditions.
"""

from dataclasses import dataclass

import torch


def _sym(X):
    return 0.5 * (X + X.T)


@dataclass
class DMFTState:
    C: torch.Tensor     # (n_T, n_T) correlation C(t_n, t_n')
    Lam: torch.Tensor   # (n_T, n_T) real conjugate field, Lam = -i dt^2 Chat
    mu: torch.Tensor    # (n_T,) Lagrange multiplier of the spherical cap

    def Chat(self, dt):
        return 1j * self.Lam / dt**2

    def flatten(self):
        return torch.cat([self.C.reshape(-1), self.Lam.reshape(-1), self.mu])

    @staticmethod
    def unflatten(z, n_T):
        k = n_T * n_T
        return DMFTState(z[:k].reshape(n_T, n_T), z[k:2 * k].reshape(n_T, n_T), z[2 * k:])


class DMFTProblem:
    """Inputs: x0, CI (n_T x n_T), Ystar (n_T x D_out), g, gamma, p, dt, d, beta.

    n_T and D_out are read from Ystar. `kappa` is the dual-ascent step for mu.
    `train_mask` (bool, n_T) selects the times S in the readout loss (default: all).
    Untrained times force yhat = 0 there, so the readout term only involves the
    block C_SS, and the ridge is lam = |S| D_out / beta (loss averaged over S).
    Rows of Ystar outside S are ignored.
    """

    def __init__(self, x0, CI, Ystar, g, gamma, p, dt, d, beta, kappa=1.0, train_mask=None,
                 device=None, dtype=torch.float64):
        Ystar = torch.as_tensor(Ystar, dtype=dtype, device=device)
        CI = torch.as_tensor(CI, dtype=dtype, device=device)
        if Ystar.ndim != 2:
            raise ValueError(f"Ystar must be (n_T, D_out), got shape {tuple(Ystar.shape)}")
        n_T, D_out = Ystar.shape
        if CI.shape != (n_T, n_T):
            raise ValueError(f"CI must be ({n_T}, {n_T}) to match Ystar, got {tuple(CI.shape)}")
        if not 0 < dt < 1:
            raise ValueError(f"need 0 < dt < 1 (discrete propagator uses (1 - dt)^k), got dt={dt}")
        if not (isinstance(p, int) and p >= 1):
            raise ValueError(f"p must be a positive int, got {p!r}")
        for name, v in (("gamma", gamma), ("d", d), ("beta", beta), ("kappa", kappa)):
            if not v > 0:
                raise ValueError(f"{name} must be > 0, got {v}")
        train_mask = (torch.ones(n_T, dtype=torch.bool) if train_mask is None
                      else torch.as_tensor(train_mask, dtype=torch.bool))
        if train_mask.shape != (n_T,) or not train_mask.any():
            raise ValueError(f"train_mask must be a bool ({n_T},) with at least one True")

        self.x0, self.g, self.gamma, self.p = float(x0), float(g), float(gamma), p
        self.dt, self.d, self.beta, self.kappa = float(dt), float(d), float(beta), float(kappa)
        self.n_T, self.D_out = n_T, D_out
        self.device, self.dtype = Ystar.device, dtype
        self.CI, self.Ystar = CI, Ystar
        self.S = torch.nonzero(train_mask).flatten().to(self.device)   # trained time indices
        self.Y_S = Ystar[self.S]

        c = 1.0 - self.dt
        idx = torch.arange(n_T, device=self.device, dtype=dtype)
        expo = idx[:, None] - 1 - idx[None, :]                       # n - 1 - m
        self.G = torch.tril(c ** expo.clamp(min=0), diagonal=-1)     # G_nm = c^(n-1-m), m < n
        self.m = self.x0 * c ** idx                                   # mean path x0 (1-dt)^(n-1)
        self.lam = self.S.numel() * D_out / self.beta                 # ridge strength
        self.eye = torch.eye(n_T, device=self.device, dtype=dtype)
        self.eye_S = torch.eye(self.S.numel(), device=self.device, dtype=dtype)

    def initial_state(self):
        C = self.d**2 * self.eye.clone()
        C[0, 0] = self.x0**2
        zeros = torch.zeros_like(C)
        return DMFTState(C, zeros, torch.zeros(self.n_T, device=self.device, dtype=self.dtype))

    def update(self, s: DMFTState) -> DMFTState:
        """One application of the fixed-point map F."""
        C, Lam, mu = s.C, s.Lam, s.mu
        dt, g, p = self.dt, self.g, self.p

        # C equation: Gaussian second moment of x under the tilted single-site measure W.
        K = g**2 * C**p + self.CI
        S0 = dt**2 * self.G @ K @ self.G.T
        A = self.eye + S0 @ Lam
        AS0 = torch.linalg.solve(A, S0)
        mb = torch.linalg.solve(A, self.m)
        C_new = _sym(AS0 + torch.outer(mb, mb))

        # Lam equation: response term + ridge readout term (on the S x S block) + cap multiplier.
        S = self.S
        Z = torch.linalg.solve(C[S][:, S] + self.lam * self.eye_S, self.Y_S)
        ridge = torch.zeros_like(C)
        ridge[S[:, None], S[None, :]] = Z @ Z.T
        resp = self.G.T @ (Lam - Lam @ C @ Lam) @ self.G
        Lam_new = _sym(p * g**2 * dt**2 * C**(p - 1) * resp
                       - self.gamma**2 * ridge
                       + dt * torch.diag(mu))

        # mu: projected dual ascent; fixed points satisfy KKT.
        mu_new = torch.relu(mu + self.kappa * (torch.diagonal(C) - self.d**2))
        return DMFTState(C_new, Lam_new, mu_new)

    def is_valid(self, s: DMFTState, tol=1e-10):
        """True where W is normalisable: I + S0 Lam has positive spectrum (.real drops
        round-off imaginary parts). C >= 0 is deliberately not required: Newton from a
        cold start passes through indefinite C (min eigenvalue ~ -80 at the first step)
        on its way to valid solutions, and some solutions sit on the PSD boundary."""
        S0 = self.dt**2 * self.G @ (self.g**2 * s.C**self.p + self.CI) @ self.G.T
        return bool(torch.linalg.eigvals(self.eye + S0 @ s.Lam).real.min() > tol)

    def log_W(self, C, Lam):
        """Closed-form log W (Gaussian integral over the single-site path)."""
        S0 = self.dt**2 * self.G @ (self.g**2 * C**self.p + self.CI) @ self.G.T
        A = self.eye + S0 @ Lam
        return -0.5 * torch.linalg.slogdet(A)[1] - 0.5 * self.m @ Lam @ torch.linalg.solve(A, self.m)

    def action(self, s: DMFTState):
        """Lagrangian L = 1/2 Tr(C Lam) - gamma^2/2 Tr(Y_S^T (C_SS + lam I)^{-1} Y_S)
        + log W - dt/2 sum mu (C_tt - d^2). Written independently of `update`; at a
        KKT point the mu term vanishes and L is the action S that weights the saddle
        (Z ~ exp(N S)): of two fixed points, the larger S dominates."""
        C, Lam, mu, S = s.C, s.Lam, s.mu, self.S
        ridge = torch.trace(self.Y_S.T @ torch.linalg.solve(C[S][:, S] + self.lam * self.eye_S, self.Y_S))
        cap = (mu * (torch.diagonal(C) - self.d**2)).sum()
        return (0.5 * torch.sum(C * Lam) - 0.5 * self.gamma**2 * ridge
                + self.log_W(C, Lam) - 0.5 * self.dt * cap)
