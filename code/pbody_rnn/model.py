"""The linear p-body RNN (paper Eq. 1-2 / SI.74).

PBodyRNN holds the three parameter tensors J, U, V and exposes the two maps that
define the network: `recurrent_term(x)` (the p-body contraction) and
`readout(x)` (the mu-P linear readout). The forward-Euler integration that uses
them lives in dynamics.py.
"""

import math

import torch
import torch.nn as nn

from .dynamics import project_sphere

ACTIVATIONS = {
    "linear": lambda x: x,
    "tanh": torch.tanh,
}


class PBodyRNN(nn.Module):
    r"""Rate RNN whose recurrent drive sums over one or more interaction orders.

    Dynamics (phi = activation), summing over the orders p_k in ``cfg.p``:

        tau * dx_i/dt = -x_i
            + sum_k (g_k / N**(p_k/2))
                    * sum_{i1..ip_k} J_k[i,i1,..] phi(x_i1)..phi(x_ip_k)
            + sum_a U[i,a] I_a(t)

    A single order p=(1,) recovers the standard matrix-J RNN, (g/sqrt(N)) * J @ phi(x);
    p=(1, 3) is the two-body + four-body mixture (the Taylor structure of a saturating
    nonlinearity: phi(x) ~ x - x**3/3 + ...).

    All of J_k, U, V are initialised i.i.d. N(0, 1) (paper, Table SI.1).
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        N = cfg.N

        n_elem = sum(N ** (pk + 1) for pk in cfg.p)
        if n_elem > cfg.mem_budget:
            raise ValueError(
                f"the J tensors would have sum_k N**(p_k+1) = {n_elem:.3g} elements "
                f"(N={N}, p={cfg.p}), exceeding mem_budget={cfg.mem_budget:.3g}. "
                f"Reduce N or the orders (a factored/low-rank J for large N at p>1 "
                f"is future work)."
            )

        self.phi = ACTIVATIONS[cfg.activation]

        # One interaction tensor per order. J_k is order-(p_k+1), shape (N,)*(p_k+1):
        # the first axis is the output neuron i, the trailing p_k axes are contracted
        # against p_k copies of phi(x). ParameterList so Langevin sees them all.
        self.Js = nn.ParameterList(
            [nn.Parameter(torch.randn((N,) * (pk + 1))) for pk in cfg.p]
        )
        self.U = nn.Parameter(torch.randn(N, cfg.Din)) if cfg.Din > 0 else None
        self.V = nn.Parameter(torch.randn(N, cfg.Dout))

        # Precompute the einsum program and gain scale for each order, e.g.
        # p_k=2 -> 'aij,i,j->a'. 'a' is the output index; the next p_k letters
        # index the contracted axes.
        self._einsums, self._scales = [], []
        for pk, gk in zip(cfg.p, cfg.g):
            out, *contract = "abcdefghijklmnopqrstuvwxyz"[: pk + 1]
            self._einsums.append(f"{out}{''.join(contract)},{','.join(contract)}->{out}")
            self._scales.append(gk / N ** (pk / 2))

    def recurrent_term(self, x):
        """Sum over orders of (g_k / N**(p_k/2)) * contraction of J_k with p_k copies
        of phi(x). Shape (N,).

        The single place the p-body structure lives: a mixture is just this loop
        over orders rather than a rewrite.
        """
        a = self.phi(x)
        total = torch.zeros(self.cfg.N, device=a.device, dtype=a.dtype)
        for J, pk, einsum, scale in zip(self.Js, self.cfg.p, self._einsums, self._scales):
            total = total + scale * torch.einsum(einsum, J, *([a] * pk))
        return total

    def input_term(self, I_t):
        """U @ I(t), shape (N,). Zero when Din == 0 (no external drive)."""
        if self.U is None:
            return torch.zeros(self.cfg.N, device=self.V.device, dtype=self.V.dtype)
        return self.U @ I_t

    def readout(self, x):
        """Linear mu-P readout y = (1 / (N*gamma)) * V^T phi(x), shape (Dout,)."""
        return (self.V.t() @ self.phi(x)) / (self.cfg.N * self.cfg.gamma)

    def initial_state(self):
        """Uniform initial condition x0 = 1 for all neurons (paper, SI.5)."""
        x0 = torch.ones(self.cfg.N, device=self.V.device, dtype=self.V.dtype)
        if self.cfg.sphere:
            x0 = project_sphere(x0, self.cfg.radius)
        return x0

    @staticmethod
    def matrix_recurrent_reference(J, x, g, N):
        """p=1 reference used in tests: (g/sqrt(N)) * J @ x."""
        return (g / math.sqrt(N)) * (J @ x)
