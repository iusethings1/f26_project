# DMFT sweep, p = 1 — analysis for paper.tex §4.1, points 1–3

## Setup

- Grid: g ∈ {1.1, 1.5, 2.0, 3.0} × γ ∈ {0.05, 0.15, 0.3, 0.5, 1.0}, p = 1 (linear).
- Settings: x0 = 1, d = 1, dt = 0.5, T = 10, so n_T = 21 with t = 0, 0.5, …, 10. The loss is on t > 0 and the target is y* = (cos 2πt/T, sin 2πt/T).
- "Untrained" means **β = 1e-3** (`tiny_beta/`) and "trained" means **β = 2000** (`big_beta/`). With β = 1e-3 the ridge is λ = |S|·D_out/β = 4·10⁴, so the readout term is about 10⁻⁹. The tiny-β C is therefore effectively the same for every γ: across γ, max|ΔC| ≤ 6·10⁻⁷ at each g. Each untrained row is one solution repeated five times.
- Code: `fixed_point_sol/sweep.py` (the solver) and `fixed_point_sol/analyze_sweep.py` (figures and `metrics.csv`).
- Ĉ convention: the solver stores the real field Λ = −iΔt²Ĉ, and we plot the real symmetric **−iĈ = Λ/Δt²**. Λ enters the single-site measure as a quadratic weight exp(−½ xᵀΛx). This is the same slot μ occupies (+Δt·diag μ, a confining term), so a positive eigenvalue suppresses a trajectory direction and a negative one amplifies it.

## Convergence

A point counts as **good** if Newton converges (residual < 1e-10) *and* C is PSD.

The solver failed in the first pass. Plain Newton from a cold start converged on only 8 of 20 big-β points and 5 of 20 tiny-β points, and two of its "converged" big-β points had an indefinite C (min eigenvalue ≈ −2). `sweep.py` now tries a sequence of fallbacks: continuation in γ, then continuation in g, then damped Anderson. It also rejects any solution whose C is not PSD.

| run | good | failed points |
|---|---|---|
| tiny_beta | 20 / 20 | none |
| big_beta | 16 / 20 | **γ = 1.0 at every g** |

- At γ = 1.0, the g = 1.1 and g = 1.5 points are close to converged (residuals 5e-6 and 1e-7, C PSD), but they are still excluded.
- The g = 2 and g = 3 failures at γ = 1.0 have an indefinite C. They are not solutions.
- (g = 2.0, γ = 0.5) failed in the sweep but was re-solved afterwards: γ-continuation from the γ = 0.3 solution with up to 2000 Newton iterations per step (1267 in total) reaches residual 1e-10 with a PSD C (min eigenvalue 9·10⁻⁸).
- Failed points appear as grey panels and are left out of every line plot.
- On all good points, complementary slackness |μ(C_tt − d²)| ≤ 5·10⁻¹⁰.

**Caveat on branches.** All trained points at g ≥ 2, and all untrained points at g ≥ 1.5, were reached by continuation. The solution found is therefore the branch connected to the lower-g or lower-γ solution, and nothing here shows it is the dominant saddle. `action` is reported in `metrics.csv`, but I did not search for competing branches.

**Untrained g = 1.1 has no active cap.** The sweep flags this as a possible low branch, but the flag is spurious. C(t,t) falls from 1 to 0.40 and climbs back only to 0.88 by t = T (`tiny_beta/Ctt_t.png`). At this gain the growth is simply too slow to reach the cap within the window.

## Point 1: spectrum and eigenvectors of C, alignment a, participation ratio

Figures: `compare_C_spectrum.png`, `alignment_PR.png`, `{tiny,big}_beta/C_heatmaps.png`, `{tiny,big}_beta/C_top_eigvecs.png`.

**Alignment a and participation ratio**

| g | a, untrained | a, trained (largest good γ) | PR, untrained | PR, trained (largest good γ) |
|---|---|---|---|---|
| 1.1 | 0.19 | 0.40 (γ = 0.5) | 3.3 | 2.9 |
| 1.5 | 0.18 | 0.36 (γ = 0.5) | 6.3 | 3.6 |
| 2.0 | 0.12 | 0.33 (γ = 0.5) | 9.7 | 4.1 |
| 3.0 | 0.07 | 0.31 (γ = 0.5) | 18.3 | 4.6 |

- **Untrained:** both quantities depend only on g. Raising g lowers a (0.19 → 0.07) and raises PR (3.3 → 18.3). Activity spreads over more modes, and fewer of them align with the task.
- **Trained:** a rises monotonically with γ at every g, and PR falls with γ.
  - The biggest change is at g = 3: a goes from 0.07 to 0.31 (×4.5) and PR from 18 to 4.6.
  - At g = 1.1 the untrained C is already low-dimensional (PR ≈ 3.3), so training mostly *rotates* the top modes toward the task rather than compressing them.
- In short, γ sets how strongly training reorganises C, and its effect is largest in the most chaotic network.

**Spectrum**
- Training mainly lifts the **top two eigenvalues**, which come out as a nearly degenerate pair with a gap to λ₃. For example:
  - g = 1.1, γ = 0.5: λ = 8.8, 7.4 | 1.8.
  - g = 3, γ = 0.5: λ = 7.3, 6.1 | 1.1.
- Untrained spectra have no such gap; at g = 3 they are 1.47, 1.35, 1.27, ….
- For g ≤ 2 the rest of the spectrum barely changes. At g = 3, training also suppresses it, by a factor of about 2–3 at γ = 0.5.
- For g ≤ 2 the spectrum drops over many decades (down to about 10⁻¹⁵), so C has low numerical rank. That is expected for the linear p = 1 network with a coherent x0.

**Eigenvectors**
- **Trained:** v₁ and v₂ form a quadrature pair, two sinusoids with one period across [0, T] (the target's frequency), shifted in phase from each other. They span roughly the same plane as (cos, sin) but are not equal to them.
  - The C heatmaps show the same thing: a band along the diagonal with negative lobes at lag ≈ T/2, which strengthen as γ grows.
  - The trained network's dominant trajectories are a 2-D oscillation at the task frequency.
- **Untrained, g ≥ 1.5:** the top eigenvectors are bumps that peak one after another late in the window. This is activity growing until the cap stops it at t = T, with no oscillatory structure.
- **Untrained, g = 1.1:** the top eigenvectors are smooth low-frequency modes.

## Point 2: spectrum and eigenvectors of Ĉ

Figures: `compare_Chat.png`, `{tiny,big}_beta/Chat_spectrum.png`, `{tiny,big}_beta/Chat_heatmaps.png`, `{tiny,big}_beta/Chat_top_eigvecs.png`.

**The untrained Ĉ is not zero when g ≥ 1.5.**
- ‖−iĈ‖_F = 1.6, 4.0 and 9.5 for g = 1.5, 2 and 3. This comes entirely from the cap multiplier at t = T, whose response term carries it back to earlier times.
- Only at g = 1.1, where the cap is inactive, is the untrained Ĉ about 0 (10⁻⁹ to 10⁻⁷, growing as γ², the leftover readout term).
- So "how far training pushes the network" is better measured by ‖Ĉ_trained − Ĉ_untrained‖_F than by ‖Ĉ‖:

| g | γ = 0.05 | 0.15 | 0.3 | 0.5 |
|---|---|---|---|---|
| 1.1 | 0.22 | 0.46 | 0.91 | 1.89 |
| 1.5 | 0.16 | 0.67 | 1.13 | 2.09 |
| 2.0 | 0.55 | 1.44 | 2.11 | 3.78 |
| 3.0 | 1.75 | 3.85 | 7.81 | 14.5 |

- The shift grows monotonically with γ at every g, and grows with g.
- At g = 3 it is about 7× larger than at g ≤ 1.5. The more chaotic network has to be pushed further from its random dynamics to produce the oscillation. This matches the much larger change in C at g = 3 seen in point 1.

**Sign and structure of the trained Ĉ**
- **g = 1.1:** the largest-magnitude eigenvalues are **negative** (−1.4 at γ = 0.5), so training *amplifies* some directions. This is consistent with C(t,t) rising from a minimum of 0.40 untrained to 0.75 trained.
- **g ≥ 1.5:** the leading eigenvalues are **positive**, i.e. confining. At g = 3 every eigenvalue is positive (0.5 to 8.5).
- **g ≥ 2, γ ≥ 0.15:** the top eigenvectors of −iĈ come in nearly degenerate pairs (e.g. 5.6, 5.6 at g = 3, γ = 0.3). They oscillate with a period of roughly 3, much faster than the task, and fade out after t ≈ 8.
  - Tentative reading: training suppresses fast fluctuations, which leaves the slow (period-T) mode dominant in C.
  - I have not checked this further than looking at the eigenvectors.

## Point 3: μ(t) and how often the cap binds

Figures: `cap_activity.png`, `{tiny,big}_beta/mu_t.png`, `{tiny,big}_beta/Ctt_t.png`.

**Untrained**
- **g ≥ 1.5:** the cap binds **only at the last time, t = T**. That is 1 of 20 times, μ(T) = 0.30, 0.62 and 1.13 for g = 1.5, 2 and 3. C(t,t) dips after t = 0 and then grows back into the cap at the end of the window.
- **g = 1.1:** the cap never binds.

**Trained**
- The fraction of times t > 0 with the cap active rises with **both g and γ**:

| g | γ = 0.05 | 0.15 | 0.3 | 0.5 |
|---|---|---|---|---|
| 1.1 | 0.05 | 0.05 | 0.15 | 0.20 |
| 1.5 | 0.05 | 0.05 | 0.25 | 0.35 |
| 2.0 | 0.05 | 0.20 | 0.45 | 0.65 |
| 3.0 | 0.35 | 0.85 | 0.90 | 0.95 |

- μ is always **largest at t = T**: μ(T) ranges from 0.006 at g = 1.1, γ = 0.05 to 1.41 at g = 3, γ = 0.5.
- The rest of μ(t) depends on g:
  - **g ≤ 1.5, and g = 2 at γ ≤ 0.3:** μ(t) is sparse and spiky. The cap binds at a few separate times where C(t,t) just touches d².
  - **g = 2, γ = 0.5:** an intermediate case. μ(t) is a dense but broken run of moderate spikes (about 0.05–0.15) from t ≈ 1.5 to 8, and the cap binds at 65% of times.
  - **g = 3:** μ(t) is a smooth plateau of about 0.05–0.2 over almost the whole window. For γ ≥ 0.15, C(t,t) is pinned at d² from t ≈ 0 to about 8 and dips only briefly near the end. At γ = 0.05 it stays pinned until t ≈ 5.5.
- Training raises the activity level. The lowest C(t,t) over t > 0 rises from the untrained value to the trained one at every point (e.g. g = 1.5: 0.52 → 0.84 at γ = 0.5), which is why the cap binds more often.
- So at p = 1, the cap is what keeps a trained, strongly chaotic network bounded. At low g it is only an occasional, local constraint.

## Open issues

1. The γ = 1.0 column is still unsolved for big β. The near-converged g = 1.1 and g = 1.5 points at γ = 1.0 could probably be finished by restarting Newton from the saved state with a higher `--max-iter`. The other three need a better path, e.g. smaller γ steps.
2. I did not check which branch dominates the saddle (point 1 vs. the action S).
3. β = 1e-3 stands in for "untrained", not the true β = 0 limit, though the readout term is already about 10⁻⁹ there.
