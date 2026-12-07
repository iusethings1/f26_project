# pbody_rnn — linear p-body task-trained RNN

A PyTorch implementation of the **p-body generalization** of the task-trained RNN
from Clark et al. 2026 (*Structure, disorder, and dynamics in task-trained
recurrent neural circuits*), SI.7. Interaction order **p** and network size **N**
are tunable, and the activation defaults to **linear** (φ(x)=x), for which p>1
still produces nonlinear/chaotic dynamics while single-site statistics stay
Gaussian.

## Model

Dynamics (Eq. 1 / SI.74), with φ the activation:

```
τ ẋ_i = −x_i + (g / N^{p/2}) Σ_{i₁…i_p} J[i,i₁,…,i_p] φ(x_{i₁})···φ(x_{i_p}) + Σ_a U[i,a] I_a(t)
```

- `p=1` recovers the standard matrix-J RNN `(g/√N) J φ(x)`.
- Readout (Eq. 2): `y = (1/Nγ) Vᵀ φ(x)` — the `1/(Nγ)` μP scaling makes **γ** the
  reservoir (γ→0⁺) ↔ task-structured (large γ) knob.
- Linear p>1 has no saturating nonlinearity, so activity is kept bounded by
  projecting `x` onto the ball `‖x‖ ≤ radius` each Euler step, i.e. the inequality
  `C(t,t) = ‖x‖²/N ≤ d²` with `radius = d·√N` (`sphere=True`, SI.7).

## Install

```bash
pip install -r requirements.txt    # torch, numpy, matplotlib
```

## Usage

```bash
# Core goal: linear p=2 on the sine task, small N, Langevin training.
python scripts/train_sine.py --N 128 --p 2 --g 1.5 --gamma 0.5 --iters 20000

# p=1 nonlinear sanity check (reproduces the paper's setting qualitatively).
python scripts/train_sine.py --N 256 --p 1 --activation tanh

# Fast feasibility check with Adam instead of Langevin.
python scripts/train_sine.py --p 2 --method gd
```

Key knobs: `--N`, `--p`, `--g`, `--gamma`, `--activation {linear,tanh}`,
`--no-sphere`, `--method {langevin,gd}`, `--beta`, `--lr`, `--iters`.

Programmatic use:

```python
from pbody_rnn import ModelConfig, TrainConfig, PBodyRNN, sine_wave_target, train, rollout

mcfg = ModelConfig(N=128, p=2, g=1.5, gamma=0.5, activation="linear", sphere=True)
model = PBodyRNN(mcfg)
target = sine_wave_target(round(mcfg.T / mcfg.dt), mcfg.dt, mcfg.T)
train(model, target, TrainConfig(method="langevin", beta=200, iters=20000))
xs, ys = rollout(model, round(5 * mcfg.T / mcfg.dt))   # autonomous 5T rollout
```

## ⚠️ Memory caveat: J has N^(p+1) entries

The recurrent tensor `J` scales as **N^(p+1)**. So **tunable N realistically means
small N when p>1**:

| p | feasible N |
|---|-----------|
| 1 | up to a few thousand |
| 2 | ~64–256 |
| 3 | ~16–40 |

`ModelConfig.mem_budget` caps the element count; `PBodyRNN` raises at construction
if `J` would exceed it. A factored / low-rank `J` for large N at p>1 is future work.

## Training

**Langevin gradient flow** (Eq. 4) is the primary method — Euler–Maruyama whose
stationary distribution is the Gibbs ensemble `P(Θ)∝exp(−βE)` that the (deferred)
DMFT is compared against. The ridge term `(1/2β)‖Θ‖²` and the injected noise
`√(2·lr/β)` both derive from the single `β`. Plain Euler–Maruyama is used, not Adam
(a diagonal preconditioner would distort the stationary distribution). `train_gd`
(Adam) exists only as a feasibility fallback and is **not** a Gibbs sampler.

## Roadmap (deferred)

- **Σ-over-p multi-order** dynamics (mixing interaction orders / Taylor-series view
  of a nonlinear φ). The p-body contraction is isolated in
  `PBodyRNN.recurrent_term`, so this becomes a loop over orders.
- Closed **linear-p DMFT solver** (Eq. SI.75–76) and theory-vs-simulation.
- Factored / low-rank `J` for large N at p>1.
- Macaque reaching task (SI.6).

## Layout

```
pbody_rnn/
  config.py     ModelConfig, TrainConfig
  model.py      PBodyRNN (J/U/V, recurrent_term, readout, memory guard)
  dynamics.py   forward-Euler rollout + ball projection (‖x‖ ≤ radius)
  tasks.py      sine_wave_target
  train.py      energy (Eq.3), train_langevin / train_gd
scripts/
  train_sine.py CLI: train + autonomous 5T rollout + plot
```
