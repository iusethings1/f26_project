# Plan 1 — Linear p-neuron task-trained RNN (tunable N and p)

> Status: proposed (not yet implemented). Target language: Python / PyTorch.
> Related docs: `proposal/proposal.tex`, `structure_disorder_dynamics.pdf` (Clark et al. 2026).
> Code lands in: `code/` (currently empty).

## 1. Context — why this exists

The semester project proposes a **linear, p-neuron generalization** of the task-trained RNN
from Clark et al. 2026 ("Structure, disorder, and dynamics in task-trained recurrent neural
circuits"). The paper uses nonlinear `tanh` with two-body (p=1) interactions and a control
parameter **γ** that interpolates between a *reservoir* regime (γ→0⁺, only readout effectively
trained) and a *task-structured / rich* regime, via a maximal-update (μP) `1/(Nγ)` readout
scaling. The paper explicitly leaves the p-body case (SI.7, Eq. SI.74–76) to future work.

The project's twist: use a **linear** activation φ(x)=x and make the **interaction order p** and
**network size N** tunable. Motivation (SI.7):
- linear + p>1 still yields **nonlinear / chaotic** autonomous dynamics;
- single-site statistics stay **Gaussian**, so the DMFT **closes without Monte Carlo**.

This first deliverable = **simulator + end-to-end training on the sine-wave toy task** (the
proposal's stated starting point). The DMFT solver and the macaque reaching task are deferred.

**Intended outcome:** a PyTorch package where setting `N, p, g, γ` (plus β and a sphere
constraint) lets you train a linear p-body RNN (weights J, U, V) to autonomously generate the
2-D sine target, and inspect how dynamics change with γ and p.

## 2. Key reference equations (from the paper)

- **Dynamics** (Eq. 1 / SI.74), with linear φ=x:
  `τ ẋ_i = −x_i + (g / N^{p/2}) · Σ_{i₁…i_p} J_{i,i₁,…,i_p} x_{i₁}···x_{i_p} + Σ_a U_ia I_a(t)`
  p=1 recovers the standard matrix-J RNN `(g/√N) J x`.
- **Readout** (Eq. 2): `y_a(t) = (1/Nγ) Σ_i V_ia x_i(t)`.
  The `1/(Nγ)` μP scaling is what makes γ the feature-learning knob.
- **Loss / energy** (Eq. 3):
  `E = (Nγ²/(2·Dout·T)) ∫₀ᵀ Σ_a (y_a − y_a⋆)² dt + (1/2β)‖Θ‖²`,  Θ = {J, U, V}.
- **Langevin gradient flow** (Eq. 4): `dΘ/ds = −∇_Θ E + √(2/β) ξ(s)`; β→∞ ⇒ deterministic GD.
- **Sine toy task** (SI.5 / Table SI.1): `y⋆(t) = [cos(2πt/T), sin(2πt/T)]`, period T=10,
  τ=1, initial condition x₀=1 for all neurons, **no external input**, Euler Δt=0.5.
  After training, roll out autonomously for **5T** to assess generalization.
- **Stability (SI.7):** linear φ with p>1 has no saturating nonlinearity, so dynamics can
  diverge → constrain ‖x‖ to a **sphere** (ref [93]) to keep activity bounded.

## 3. Design decisions (confirmed)

| Decision | Choice | Rationale |
|---|---|---|
| Framework | **PyTorch** | Autograd BPTT; ergonomic for debugging unstable p>1 dynamics and for frequent N/p changes. JAX recompiles on every shape change, which hurts interactive N/p sweeps (its steady-state speed edge on small-N sequential loops is real but outweighed here). |
| Scope | Simulator + training on sine task | Matches the proposal's starting point. |
| Norm constraint | **Spherical, toggleable** (`sphere: bool`, radius default √N → per-neuron O(1)) | Required for bounded linear p>1 dynamics (SI.7). |
| Training | **Langevin gradient flow (Euler–Maruyama), finite β** — the training method | The DMFT describes the equilibrium Gibbs ensemble `P(Θ)∝exp(−βE)`; **only** Langevin (Eq. 4) samples it, so it is required for any DMFT-vs-simulation comparison. Needs finite β, correct per-parameter noise `√(2η/β)`, the `(1/2β)‖Θ‖²` ridge (= Gaussian prior), equilibration, and seed-averaging. The paper trains the sine task exactly this way (β=2000, 10 seeds, Table SI.1). **Fallback only:** plain GD/Adam as a feasibility check *if* Langevin fails to fit the task — it converges to a single optimizer-biased minimizer, not a Gibbs sample, so its statistics need not match the DMFT and it is not used for the science. |

## 4. Critical constraint — tensor memory

`J` has **N^(p+1)** entries. N=2500, p=2 → ~10¹⁰ floats (infeasible). So **tunable N
realistically means small N when p>1** (p=2 → N ≈ 64–256; p=1 → N up to a few thousand).
The model will compute `N^(p+1)` at construction and raise a clear error/warning above a
configurable budget. A factored/low-rank J for large N at p>1 is noted future work.

## 5. Files to create (greenfield)

```
code/
  pbody_rnn/
    __init__.py
    config.py     # ModelConfig(N, p, g, gamma, tau, dt, T, Din, Dout, sphere, radius,
                  #   activation='linear') + TrainConfig(beta, lr, iters, burn_in, n_seeds,
                  #   grad_clip, seed)  # Langevin params; `gd_fallback: bool` optional
    model.py      # PBodyRNN(nn.Module): params J=(N,)*(p+1), U=(N,Din), V=(N,Dout),
                  #   all init N(0,1) i.i.d. (paper); recurrent_term(x) via einsum;
                  #   readout(x) = V.T @ x / (N*gamma); pluggable activation (identity default).
    dynamics.py   # forward-Euler loop (step dt/tau); optional sphere projection
                  #   x <- radius * x/||x|| each step; rollout(steps) returning x & y traces.
    tasks.py      # sine_wave_target(t, T) -> [cos, sin]; task registry.
    train.py      # loss (MSE + ridge = Gaussian prior, Eq.3 scaling); train_langevin
                  #   (Euler–Maruyama on Θ: Θ -= lr*∇E; Θ += sqrt(2*lr/beta)*z) with burn-in
                  #   + seed-averaging. train_gd (Adam) present only as a fit fallback.
  scripts/
    train_sine.py # CLI: build config, train, autonomous rollout 5T, save/plot y vs y*.
  requirements.txt  # torch, numpy, matplotlib
  README.md         # usage, the N^(p+1) memory caveat, how to vary N/p/g/gamma.
```

### Implementation notes
- **General-p contraction** (`model.recurrent_term`): build the `einsum` string
  programmatically — p=2 → `'ijk,j,k->i'` — contracting the last p axes of J with p copies of
  x, then scale by `g / N**(p/2)`. Assert the p=1 path equals `(g/√N) J @ x`.
- Keep `activation` pluggable (identity default, `tanh` available) so the paper's p=1 nonlinear
  result can be reproduced as a sanity check.
- Sine task: `Din=0` so the input term drops; `x0 = ones(N)`; integrate `T/dt` steps for the
  training loss, `5T/dt` steps for generalization eval.
- Ridge term and Langevin noise both derive from the single `beta` and must stay consistent
  (both encode the Gaussian prior / temperature — changing one without the other changes the
  sampled distribution). Use plain **Euler–Maruyama, not Adam**, for the Langevin path: Adam's
  diagonal preconditioner distorts the Gibbs stationary distribution and breaks detailed
  balance. Optionally Metropolis-adjust (MALA) to remove the O(η) discretization bias.

## 6. Verification (end-to-end)

1. **Unit checks:** p=1 recurrent_term == `(g/√N) J x`; sphere projection holds ‖x‖=radius
   across steps; readout `1/(Nγ)` scaling correct.
2. **Nonlinear p=1 sanity:** `activation=tanh`, small N — training MSE on sine decreases and
   autonomous rollout tracks target (reproduces paper's qualitative behavior).
3. **Linear p=2 core goal:** small N (~128), `activation=linear`, `sphere=True` — confirm
   (a) unconstrained diverges / constrained stays bounded, (b) training reduces MSE,
   (c) autonomous 5T rollout sustains oscillation. Run `scripts/train_sine.py`, save a plot
   of y(t) vs y⋆(t).
4. **γ knob:** γ→0 (reservoir) vs larger γ (structured) give qualitatively different internal
   dynamics at fixed g.
5. **Langevin sampling:** the chain equilibrates (burn-in) and order parameters (e.g. `C(t,t')`)
   stabilize; independent seeds at matched (g,γ,β) give consistent statistics — this is the
   Gibbs ensemble the deferred DMFT solver will be compared against. (GD fallback, if used, only
   checked for reaching comparably low training loss.)

## 7. Deferred (future work)
- Closed linear-p **DMFT solver** (Eq. SI.75–76: `C = (Σ₀⁻¹ − Ĉ)⁻¹`, `Σ₀ = C_I + g²C^⊙p`)
  and theory-vs-simulation comparison.
- Factored / low-rank J for large N at p>1.
- Macaque reaching task (SI.6).
