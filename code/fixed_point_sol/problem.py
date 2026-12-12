"""The linear p-body DMFT of the *capped* network as a fixed-point problem z = F(z), z = (C, Lam, mu).

Implements the boxed equations of paper/dmft_eqs/dmft_eqs.tex. The cap acts in the dynamics: the
single site obeys x(t_n) = [(1 - dt) x(t_{n-1}) + dt eta(t_{n-1})] / (1 + dt mu(t_n)), so mu enters
the propagator G and the mean path m, not the conjugate field. Numerical choices:
  * the real variable Lam = -i dt^2 Chat is iterated (Chat = i Lam / dt^2);
  * finite-beta ridge: C^{-1} -> (C + lam I)^{-1}, lam = |S| D_out / beta;
  * the active set A = {n : cap binds} is held fixed inside F (`self.active`) and updated by an
    outer loop (solvers.ActiveSetSolver). For n in A: C(t_n, t_n) = d^2, mu(t_n) is moved by dual
    ascent until the C equation gives d^2, and Lam_nn comes from the mu saddle
    [G^T Lam C]_{n-1, n} = 0 instead of the Lam equation. For n not in A: mu(t_n) = 0.
  * corner times (`self.corner`, the marginal case of dmft_eqs.tex Step 14): mu(t_n) = 0 and
    C(t_n, t_n) = d^2 both hold, and Lam_nn is moved until the C equation gives d^2; neither the
    C_nn nor the mu_n saddle is imposed. ActiveSetSolver marks a time as a corner when it would
    otherwise flip between the two pieces forever (neither piece has a stationary point).
"""

from dataclasses import dataclass

import torch


def _sym(X):
    return 0.5 * (X + X.T)


@dataclass
class DMFTState:
    C: torch.Tensor     # (n_T, n_T) correlation C(t_n, t_n')
    Lam: torch.Tensor   # (n_T, n_T) real conjugate field, Lam = -i dt^2 Chat
    mu: torch.Tensor    # (n_T,) cap leak mu(t_n); mu[0] is unused (x(t_1) = x0 is fixed)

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
    `active` (bool, n_T) is the active set used by `update`; ActiveSetSolver manages it.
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
        if not x0**2 <= d**2:
            raise ValueError(f"need x0^2 <= d^2 (x(t_1) = x0 is not capped), got x0={x0}, d={d}")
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

        self.c = 1.0 - self.dt
        self.idx = torch.arange(n_T, device=self.device, dtype=dtype)
        self.expo = (self.idx[:, None] - 1 - self.idx[None, :]).clamp(min=0)   # n - 1 - m
        self.lam = self.S.numel() * D_out / self.beta                 # ridge strength
        self.eye = torch.eye(n_T, device=self.device, dtype=dtype)
        self.eye_S = torch.eye(self.S.numel(), device=self.device, dtype=dtype)
        self.active = torch.zeros(n_T, dtype=torch.bool, device=self.device)
        self.corner = torch.zeros(n_T, dtype=torch.bool, device=self.device)

    def propagator(self, mu):
        """G (n_T x n_T) and m (n_T,) of the capped single site (dmft_eqs.tex, Step 10):
        G_nm = (1-dt)^(n-1-m) prod_{j=m+1}^{n} 1/(1 + dt mu_j) for m < n, m_n = x0 (1-dt)^n prod_{j<=n} ...
        (0-based n; mu[0] unused)."""
        log_s = torch.cat([torch.zeros(1, device=mu.device, dtype=mu.dtype), -torch.log1p(self.dt * mu[1:])])
        L = torch.cumsum(log_s, 0)                                   # L_n = sum_{j<=n} log s_j
        G = torch.tril(self.c ** self.expo * torch.exp(L[:, None] - L[None, :]), diagonal=-1)
        m = self.x0 * self.c ** self.idx * torch.exp(L)
        return G, m

    def _C_of(self, C, Lam, mu):
        """<x x^T>_W: the C equation (first boxed line)."""
        G, m = self.propagator(mu)
        S0 = self.dt**2 * G @ (self.g**2 * C**self.p + self.CI) @ G.T
        A = self.eye + S0 @ Lam
        mb = torch.linalg.solve(A, m)
        return _sym(torch.linalg.solve(A, S0) + torch.outer(mb, mb)), G

    def initial_state(self):
        """Exact beta -> 0 solution (Lam = 0, readout dropped): solved forward in time, since G is
        causal. At each step mu(t_n) is the leak that brings C(t_n, t_n) down to min(d^2, uncapped).
        Also sets self.active to its active set. A good warm start at any beta."""
        C = torch.zeros(self.n_T, self.n_T, device=self.device, dtype=self.dtype)
        C[0, 0] = self.x0**2
        Lam = torch.zeros_like(C)
        mu = torch.zeros(self.n_T, device=self.device, dtype=self.dtype)
        keep = torch.zeros(self.n_T, device=self.device, dtype=self.dtype)
        for n in range(1, self.n_T):                  # rows/cols <= n of C are final after step n
            keep[n] = 1.0                             # later rows are not yet meaningful (and can
            mask = torch.outer(keep + (self.idx == 0), keep + (self.idx == 0))   # overflow): zero them
            C, _ = self._C_of(C, Lam, mu)
            C = C * mask
            if C[n, n] > self.d**2:
                mu[n] = (torch.sqrt(C[n, n]) / self.d - 1) / self.dt
                C, _ = self._C_of(C, Lam, mu)
                C = C * mask
        self.active = mu > 0
        return DMFTState(C, Lam, mu)

    def boundary_state(self):
        """Cold start on the active branch: C = d^2 I (C(t_1, t_1) = x0^2), Lam = 0, mu = 0, and the
        cap active at every t > 0 (sets self.active). Reaches trained solutions that the beta -> 0
        start cannot, e.g. where the untrained activity decays to zero."""
        C = self.d**2 * self.eye.clone()
        C[0, 0] = self.x0**2
        self.active = torch.ones(self.n_T, dtype=torch.bool, device=self.device)
        self.active[0] = False
        return DMFTState(C, torch.zeros_like(C), torch.zeros(self.n_T, device=self.device, dtype=self.dtype))

    def update(self, s: DMFTState) -> DMFTState:
        """One application of the fixed-point map F, with the active set self.active held fixed."""
        C, Lam, mu = s.C, s.Lam, s.mu
        dt, g, p, act = self.dt, self.g, self.p, self.active

        # C equation: Gaussian second moment of x under the tilted single-site measure W,
        # with the mu-dependent propagator.
        C_new, G = self._C_of(C, Lam, mu)

        # Lam equation: response term + ridge readout term (on the S x S block). No mu term.
        S = self.S
        Z = torch.linalg.solve(C[S][:, S] + self.lam * self.eye_S, self.Y_S)
        ridge = torch.zeros_like(C)
        ridge[S[:, None], S[None, :]] = Z @ Z.T
        resp = G.T @ (Lam - Lam @ C @ Lam) @ G
        Lam_new = _sym(p * g**2 * dt**2 * C**(p - 1) * resp - self.gamma**2 * ridge)

        # Active times: Lam_nn from the mu saddle [G^T Lam C]_{n-1, n} = 0, which is linear in Lam_nn
        # with coefficient G_{n, n-1} C_nn; C_nn pinned at d^2; mu moved until the C equation gives d^2.
        # Inactive times: mu = 0, and C_nn, Lam_nn from their usual equations.
        a = act.to(self.dtype)
        R = G.T @ Lam @ C
        n1 = torch.arange(1, self.n_T, device=self.device)
        r = torch.cat([R.new_zeros(1), R[n1 - 1, n1]])                       # [G^T Lam C]_{n-1, n}
        coef = torch.cat([R.new_ones(1), G[n1, n1 - 1] * torch.diagonal(C)[1:]])
        Lam_nn = torch.diagonal(Lam) - r / coef
        # Corner times: mu = 0, C_nn pinned at d^2, Lam_nn moved until the C equation gives d^2.
        k = self.corner.to(self.dtype)
        Lam_k = torch.diagonal(Lam) + self.kappa * (torch.diagonal(C_new) - self.d**2)
        Lam_new = Lam_new + torch.diag(a * (Lam_nn - torch.diagonal(Lam_new)) + k * (Lam_k - torch.diagonal(Lam_new)))
        mu_new = a * (mu + self.kappa * (torch.diagonal(C_new) - self.d**2))
        C_new = C_new + torch.diag((a + k) * (self.d**2 - torch.diagonal(C_new)))
        return DMFTState(C_new, Lam_new, mu_new)

    def is_valid(self, s: DMFTState, tol=1e-10):
        """True where W is normalisable: every 1 + dt mu > 0 (so G is defined) and I + S0 Lam has
        positive spectrum (.real drops round-off imaginary parts). C >= 0 is deliberately not
        required: Newton passes through indefinite C on its way to valid solutions."""
        if not bool((1 + self.dt * s.mu[1:] > tol).all()):
            return False
        G, _ = self.propagator(s.mu)
        S0 = self.dt**2 * G @ (self.g**2 * s.C**self.p + self.CI) @ G.T
        return bool(torch.linalg.eigvals(self.eye + S0 @ s.Lam).real.min() > tol)

    def log_W(self, C, Lam, mu):
        """Closed-form log W (Gaussian integral over the capped single-site path)."""
        G, m = self.propagator(mu)
        S0 = self.dt**2 * G @ (self.g**2 * C**self.p + self.CI) @ G.T
        A = self.eye + S0 @ Lam
        return -0.5 * torch.linalg.slogdet(A)[1] - 0.5 * m @ Lam @ torch.linalg.solve(A, m)

    def action(self, s: DMFTState):
        """S = 1/2 Tr(C Lam) - gamma^2/2 Tr(Y_S^T (C_SS + lam I)^{-1} Y_S) + log W(C, Lam, mu).
        Written independently of `update`. There is no mu (C - d^2) term: the cap acts through the
        dynamics (inside log W) and the domain. A solution is a stationary point of S on the
        domain: dS/dLam = 0; dS/dC = 0 except at active diagonal entries; dS/dmu_n = 0 at active n."""
        C, Lam, mu, S = s.C, s.Lam, s.mu, self.S
        ridge = torch.trace(self.Y_S.T @ torch.linalg.solve(C[S][:, S] + self.lam * self.eye_S, self.Y_S))
        return 0.5 * torch.sum(C * Lam) - 0.5 * self.gamma**2 * ridge + self.log_W(C, Lam, mu)
