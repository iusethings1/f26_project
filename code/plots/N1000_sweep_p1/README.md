# N = 1000 simulations, p = 1, gamma = 0.5 — same figures as plots/dmft_sweep_p=1

**big_beta (beta = 2000) is a SNAPSHOT of chains that had NOT passed the equilibration check**
(Geweke |z| < 2 and R-hat < 1.05 on data term, |Theta|^2/n, Tr C, a, PR). Snapshot at 200k
Langevin iterations per seed (lr = 0.05, no clipping), burn-in = 100k, 3 seeds pooled.
Diagnostics at the snapshot: `equilibration_snapshot.csv`. Seed-to-seed |SE(C)|_F/|C|_F ~ 0.7-0.9%.
Data: `results/N1000_sweep_p1_snapshot/`. The full sweep (`scripts/sweep_N1000.py`) was still
extending the chains when these were made.

- tiny_beta (beta = 1e-3): J, V drawn from the N(0,1) prior (exact beta -> 0 Gibbs measure),
  50 independent draws averaged. Final.
- C(t_n, t_m) = (1/N) sum_i x_i(t_n) x_i(t_m) on t = 0, 0.5, ..., 10.
- mu(t) = (|x_pre|/radius - 1)_+ / dt from the sphere projection (not the DMFT multiplier).
- Chat: tiny beta only, root of the DMFT Lam-equation with the empirical C, mu, continued from
  the DMFT root; delta-method SE ~1-2%. Failed at g = 3 (branch folds). Not computed at big beta
  (Lam is O(1)-sensitive to 1% errors in C there). So no compare_Chat.png.
- C_DMFT_minus_RNN_gamma0.5.png: new; titles give |C_DMFT - C_RNN|_F / |C_DMFT|_F.
- `provisional/`: earlier horizontal C heatmaps/spectra (chains at ~120-160k; big-beta spectra
  below ~1e-6 are float32 round-off).
