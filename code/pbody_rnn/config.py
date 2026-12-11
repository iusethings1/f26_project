"""Configuration dataclasses for the linear p-body RNN.

ModelConfig describes the network and its dynamics; TrainConfig describes the
Langevin gradient-flow training loop. Both are plain dataclasses so they are easy
to construct, print, and sweep over.
"""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """Network architecture and dynamics (paper Eq. 1-2 / SI.74).

    `p` is a tuple of interaction orders: the recurrent drive is the sum over
    orders of one order-p_k term each (SI.7's sum-over-orders / Taylor view).
    A single int is accepted and promoted to a 1-tuple, so `p=2` and `p=(2,)`
    are equivalent; `p=(1, 3)` is the two-body + four-body mixture.

    Each order k has its own interaction tensor J_k with N**(p_k+1) entries, so
    large N is only feasible for small orders. `mem_budget` caps the *total*
    element count across orders and the model raises at construction if it is
    exceeded (see model.PBodyRNN).

    `g` is the recurrent gain. A scalar is shared across all orders; a tuple
    gives one gain per order (and must match len(p)).
    """

    N: int                      # number of neurons
    p: int | tuple[int, ...] = 1   # interaction order(s). (1,) -> standard matrix-J RNN.
    g: float | tuple[float, ...] = 1.0   # recurrent gain(s): scalar shared, or one per order.
    gamma: float = 1.0          # readout / feature-learning knob (mu-P 1/(N*gamma) scaling)
    tau: float = 1.0            # single-neuron time constant
    dt: float = 0.5             # Euler integration step (paper: 0.5)
    T: float = 10.0             # task/target period, in units of tau (paper: 10)
    Din: int = 0                # input dimension (sine task uses 0 -> no external drive)
    Dout: int = 2               # output dimension (sine task: [cos, sin])
    activation: str = "linear"  # 'linear' (phi(x)=x) or 'tanh'
    sphere: bool = True         # constrain ||x|| <= `radius` each step, i.e. C(t,t) <= d^2 (SI.7 stability)
    radius: float | None = None   # ball radius = d*sqrt(N); defaults to sqrt(N) (d = 1)
    mem_budget: int = 2 * 10**8   # max allowed total elements across all J_k before raising

    def __post_init__(self):
        # Normalise p to a tuple of ints, g to a matching tuple of floats.
        self.p = (self.p,) if isinstance(self.p, int) else tuple(self.p)
        if isinstance(self.g, (int, float)):
            self.g = tuple(float(self.g) for _ in self.p)
        else:
            self.g = tuple(float(x) for x in self.g)
            if len(self.g) != len(self.p):
                raise ValueError(
                    f"g has {len(self.g)} gains but p has {len(self.p)} orders; "
                    "pass a scalar g (shared) or one gain per order."
                )
        if self.radius is None:
            self.radius = float(self.N) ** 0.5


@dataclass
class TrainConfig:
    """Langevin gradient-flow training (paper Eq. 4 / Table SI.1).

    Defaults are lighter than the paper (N=2500, beta=2000, 75k iters) so the
    loop iterates quickly on small N; scale up once the simulator is trusted.
    """

    beta: float = 200.0         # inverse temperature (paper: 2000)
    lr: float = 0.05            # Langevin step size (paper: 0.05)
    iters: int = 20000          # training iterations (paper: 75000)
    burn_in: int = 2000         # iterations to discard before treating chain as equilibrated
    n_seeds: int = 1            # independent runs to average statistics over
    grad_clip: float | None = None  # gradient-norm clip (None disables; clipping the ridge term breaks Gibbs sampling)
    seed: int = 0               # base RNG seed
    log_every: int = 500        # iterations between loss prints
    method: str = "langevin"    # 'langevin' (primary) or 'gd' (Adam feasibility fallback)
