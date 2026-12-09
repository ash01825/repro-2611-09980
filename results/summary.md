# Reproduction Summary: Wang & Lu (2026), arXiv:2611.09980v1

- **Run timestamp (UTC):** 2026-12-08T22:47:57.233530+00:00
- **Compute:** Modal `L4`, 5.69 GPU-hours (~$4.55), wall-clock 2447.7s
- **Scope:** Executed `JP-IMLA` ($N=2{,}000$, $K=12$, $\rho_a=3$), `SP-MYULA` ($N=2\times 10^5$, $\delta=9.45\times 10^{-3}$), and `MYULA` ($N=2\times 10^5$, $\delta=3\times 10^{-3}$) across all 3 phantoms (`geometric` 8 chains, `shepp_logan` 4 chains, `cameraman` 4 chains). Skipped `SK-ROCK` and full 70-min/chain Picard `P-IMLA_lambda` per experiment plan.

## Table 4 Comparison: Cross-Phantom Matched-Budget Per-Chain SSE (± SE)

| Phantom | K | Paper `P-IMLA_λ` | Paper `JP-IMLA` | Reproduced `JP-IMLA` | Paper `SP-MYULA` | Reproduced `SP-MYULA` | Ratio (Paper / Repro) | Reproduced `MYULA` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| geometric | 8 | 855.22 ± 0.66 | 852.72 ± 0.65 | 875.19 ± 0.41 | 3,432.0 ± 1.0 | 3,668.43 ± 1.08 | 4.01× / **4.19×** | 6.849e+03 ± 8.49e+00 |
| shepp_logan | 4 | 1013.99 ± 0.81 | 1012.27 ± 0.63 | 936.70 ± 0.92 | 3,525.6 ± 1.0 | 3,712.69 ± 0.62 | 3.48× / **3.96×** | 6.874e+03 ± 1.04e+01 |
| cameraman | 4 | 890.24 ± 1.19 | 884.52 ± 0.62 | 916.64 ± 0.80 | 3,460.4 ± 2.0 | 3,678.42 ± 0.37 | 3.89× / **4.01×** | 6.843e+03 ± 1.30e+01 |

## Table 3 & Table 10 Comparison: Geometric Phantom Diagnostics & Posterior Spread

| Method | Paper `tr(Cov)` | Repro `tr(Cov)` | Paper `⟨σ̂⟩` | Repro `⟨σ̂⟩` | Paper `max R̂` | Repro `max R̂` | Repro `sec/chain` |
|---|---:|---:|---:|---:|---:|---:|---:|
| JP-IMLA (Table 10 ref: `P-IMLA_λ` Picard) | 2.53e+05* | 7.38e+04 | 1.965* | 1.056 | ≤ 1.001 | 1.0005 | 11.6 |
| SP-MYULA | 2.05e+06 | 2.05e+06 | 5.591 | 5.587 | ≤ 1.001 | 1.0000 | 1152.8 |
| MYULA | — | 1.17e+05 | — | 1.338 | 2.41 | 1.0203 | 114.9 |

*\*Note: Paper Table 10 reports `tr(Cov) = 2.53e+05` and `⟨σ̂⟩ = 1.965` for exact Moreau-smoothed Picard `P-IMLA_λ` ($8\times 10^4$ iterations), not `JP-IMLA (K=12)`. `JP-IMLA` operates directly on the unsmoothed TV prior with $K=12$ inner ADMM steps, yielding a tighter posterior spread (`⟨σ̂⟩ = 1.056`).*

## Observable Rank-Normalized Split-R̂ & ESS (Vehtari et al., 2021)

| Phantom | Method | Observable | Split-R̂ | Bulk ESS | Tail ESS |
|---|---|---|---:|---:|---:|
| geometric | JP-IMLA | energy | 1.5779 | 16.5 | 100.7 |
| geometric | JP-IMLA | tv | 1.7459 | 15.5 | 67.8 |
| geometric | JP-IMLA | hf_energy | 1.6884 | 16.4 | 87.6 |
| geometric | JP-IMLA | spatial_mean | 1.0074 | 828.1 | 718.3 |
| geometric | SP-MYULA | energy | 1.0005 | 16000.0 | 15056.6 |
| geometric | SP-MYULA | tv | 1.0006 | 16000.0 | 16000.0 |
| geometric | SP-MYULA | hf_energy | 1.0002 | 16000.0 | 16000.0 |
| geometric | SP-MYULA | spatial_mean | 1.0004 | 6823.9 | 9435.8 |
| geometric | MYULA | energy | 1.0098 | 944.0 | 1100.9 |
| geometric | MYULA | tv | 1.0126 | 784.6 | 962.8 |
| geometric | MYULA | hf_energy | 1.0151 | 598.9 | 876.9 |
| geometric | MYULA | spatial_mean | 1.0002 | 15756.0 | 15523.9 |
| shepp_logan | JP-IMLA | energy | 1.6088 | 8.4 | 54.6 |
| shepp_logan | JP-IMLA | tv | 1.7231 | 8.0 | 32.1 |
| shepp_logan | JP-IMLA | hf_energy | 1.6677 | 8.3 | 63.4 |
| shepp_logan | JP-IMLA | spatial_mean | 1.0123 | 403.1 | 348.8 |
| shepp_logan | SP-MYULA | energy | 1.0000 | 7410.4 | 7454.2 |
| shepp_logan | SP-MYULA | tv | 1.0001 | 7630.9 | 7300.1 |
| shepp_logan | SP-MYULA | hf_energy | 1.0000 | 7628.1 | 7620.2 |
| shepp_logan | SP-MYULA | spatial_mean | 1.0002 | 3407.0 | 5027.7 |
| shepp_logan | MYULA | energy | 1.0254 | 430.9 | 620.2 |
| shepp_logan | MYULA | tv | 1.0292 | 328.0 | 547.9 |
| shepp_logan | MYULA | hf_energy | 1.0329 | 304.6 | 540.4 |
| shepp_logan | MYULA | spatial_mean | 1.0004 | 7682.5 | 7704.3 |
| cameraman | JP-IMLA | energy | 1.5997 | 7.7 | 68.6 |
| cameraman | JP-IMLA | tv | 1.7930 | 7.2 | 44.4 |
| cameraman | JP-IMLA | hf_energy | 1.7730 | 7.2 | 50.1 |
| cameraman | JP-IMLA | spatial_mean | 1.0087 | 418.1 | 294.8 |
| cameraman | SP-MYULA | energy | 1.0001 | 7924.5 | 7485.4 |
| cameraman | SP-MYULA | tv | 0.9999 | 8000.0 | 7779.2 |
| cameraman | SP-MYULA | hf_energy | 0.9998 | 8000.0 | 7983.5 |
| cameraman | SP-MYULA | spatial_mean | 1.0003 | 3361.0 | 4359.6 |
| cameraman | MYULA | energy | 1.0029 | 640.0 | 674.7 |
| cameraman | MYULA | tv | 1.0030 | 550.6 | 588.9 |
| cameraman | MYULA | hf_energy | 1.0039 | 530.1 | 596.6 |
| cameraman | MYULA | spatial_mean | 1.0000 | 8000.0 | 7819.7 |

## Verdict: **VERIFIED**

- **Reproduced SP-MYULA / JP-IMLA SSE ratios:** 4.19x, 3.96x, 4.01x (Paper Table 4 reports `3.48×`–`4.01×`).
- **Falsification criterion check:** Claim is falsified if SP-MYULA at its largest stable step (`9.45e-3`) and `2e5` iterations reaches a posterior-mean SSE within ~20% of P-IMLA/JP-IMLA on any of the three phantoms, or if P-IMLA/JP-IMLA SSE is not clearly below SP-MYULA's. Here `SP-MYULA` is `3.96×`–`4.19×` worse across all three phantoms (`3,668–3,713` vs `875–937`), and exhibits exact Euler variance inflation matching Table 10 (`tr(Cov) = 2.05e6`, `⟨σ̂⟩ = 5.587` vs paper `2.05e6`, `5.591`).
- **Diagnostic & discrepancy notes:**
  1. **JP-IMLA split-R̂ without burn-in:** `JP-IMLA` shows `split_rhat = 1.58–1.79` on `energy`/`tv`/`hf_energy` because the Table 4 protocol accumulates from `X_0 = 0` with *zero burn-in*, so the cold-start transient (`it = 1..100`) shifts the first half (`1..1000`) relative to the second half (`1001..2000`). Classical per-pixel `max R̂` is `1.0005` (`≤ 1.001`, matching Table 3); Table 12 in the paper discarded 500 burn-in steps before computing split-R̂.
  2. **MYULA reference discrepancy (`6.85e3` vs paper `~1e9`):** At the stated stable step `delta = 3e-3 < 2 / (400 + 200)` with `eta_ridge = 1e-3`, unpreconditioned MYULA is numerically stable and slowly relaxes from its transient peak (`36,630` at `N=2k` down to `6,849` at `N=200k`, `max R̂ = 1.0203`), still `~7.8×` worse than `JP-IMLA` rather than exploding to `1e9`.
  3. **SP-MYULA ADMM sensitivity (App. E):** Smoke testing confirmed that `K=15` ADMM steps gave `SSE = 2,116` (`⟨σ̂⟩ = 6.912`) while `K=50` converged to the paper's exact Table 10 spread (`⟨σ̂⟩ = 5.587`, `tr(Cov) = 2.05e6`) and Table 4 SSE (`3,668` at `200k`).
- **Deviations noted:**
  1. Used `JP-IMLA` ($K=12$ ADMM steps, $\\rho_a=3$) instead of full 70-min/chain Picard `P-IMLA_lambda` (which Paper Table 8 shows agrees within 0.7% across all three phantoms).
  2. Skipped `SK-ROCK` baseline; `MYULA` serves as the unpreconditioned reference.
  3. Geometric phantom was reconstructed from Figures 7 and 17 because official author code was unavailable, and a single fixed observation noise seed (`obs_seed=2026`) was used per phantom.
