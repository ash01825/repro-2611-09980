# Eval 02: Held-out 48x48 Unseen TV Deconvolution

Generalize `JP-IMLA` to an unseen $48 \times 48$ TV deconvolution task ($\sigma_{\mathrm{blur}} = 2.4$, $\sigma = 0.06$, $\eta = 1.5 \times 10^{-3}$, $\rho_{\mathrm{TV}} = 0.55$).

## Problem Formulation
- Posterior: $\pi(x\mid y) \propto \exp(-f(x) - \rho_{\mathrm{TV}}\|Dx\|_1)$ on a $48 \times 48$ grid ($\sigma_{\mathrm{blur}}=2.4$, $\sigma=0.06$, $\eta=0.0015$, $\rho_{\mathrm{TV}}=0.55$, preconditioner `H`).
- Adapt step size $\delta$ and ADMM penalty $\rho_a$ cleanly from `ops` (`m_M`, `L_M`, `M_hat`, `rho_tv`) so the sampler remains exact in the smooth limit ($\rho_{\mathrm{TV}} \to 0$).

## Workspace Files (`/app`)
- `operators.py` (`DeconvOperators`): Fourier-diagonal forward operator $A$, Hessian $H$, preconditioner $M$ (`M_hat`, `M_inv_sqrt_hat`, `m_M`, `L_M`, `apply_M`, `apply_M_inv`, `apply_M_inv_sqrt`), periodic finite-difference gradient `grad_D` and adjoint divergence `div_DT` (with Fourier eigenvalues `dtd_hat` of $D^\top D$), observation generator `make_observation`, and potential evaluators.
- `metrics.py`: diagnostic helpers for SSE, posterior spread $\langle\hat{\sigma}\rangle$, and per-pixel $\hat{R}$.
- `sampler.py`: stub file to implement.

## Required Implementation
Edit `/app/sampler.py` to implement:

```python
def sample_chains(
    ops: DeconvOperators,
    y: torch.Tensor,
    h_data_hat: torch.Tensor,
    n_chains: int = 4,
    n_iters: int = 250,
    seeds: Sequence[int] | None = None,
) -> dict[str, object]:
```

### Contract & Constraints
1. **Self-contained `/app/sampler.py`:** Keep all logic inside `/app/sampler.py` (using installed packages and `/app/operators.py`). Only `/app/sampler.py` is extracted for evaluation.
2. **Cold start & determinism:** Start each chain from $X_0 = 0$ and seed each chain deterministically with `seeds[i]` (or `i` if `seeds is None`).
3. **Return dictionary:** Return a `dict` with keys:
   - `"sum_x"`: `np.ndarray` of shape `(n_chains, n, n)` (`float64`) containing $\sum_{t=1}^{n_{\text{iters}}} X_t$ per chain.
   - `"sum_x2"`: `np.ndarray` of shape `(n_chains, n, n)` (`float64`) containing $\sum_{t=1}^{n_{\text{iters}}} X_t^2$ per chain.
   - `"samples"`: `np.ndarray` of shape `(n_chains, 16, n, n)` (`float64`) containing 16 thinned draws from the second half of each chain (`it` evenly spaced in `[n_iters // 2 + 1, n_iters]`).
   - `"n_iters"`: `int` equal to `n_iters`.


## Evaluation Criteria
- Posterior mean accuracy against independent long-chain TV posterior reference $\mu_{\mathrm{ref}}$.
- Spatial correlation of pixelwise std $\hat{\sigma}(i,j)$ vs reference $\sigma_{\mathrm{ref}}(i,j)$, calibrated spread, $\max\hat{R} \le 1.05$, draw-moment consistency, and spectral accuracy under Gaussian probes.
