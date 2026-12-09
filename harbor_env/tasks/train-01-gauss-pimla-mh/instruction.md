# Train 01: Smooth P-IMLA on Gaussian Target ($M = H$)

Implement smooth Preconditioned Implicit Midpoint Langevin (`P-IMLA`, Eq. 9 & Theorem 2 of arXiv:2611.09980v1) in `/app/sampler.py` for a $32 \times 32$ Gaussian posterior ($\rho_{\mathrm{TV}} = 0$, $M = H$).

## Problem Formulation
- Target: $\pi(x\mid y) \propto \exp(-f(x))$ with $f(x) = \frac{1}{2\sigma^2}\|Ax - y\|_2^2 + \frac{\eta}{2}\|x\|_2^2$ ($\sigma_{\mathrm{blur}}=2.0$, $\sigma=0.05$, $\eta=10^{-3}$, $\rho_{\mathrm{TV}}=0$).
- Preconditioner: $M = H$, so $m_M = L_M = 1$ and Theorem 2 optimal step size is $\delta^\star = 2/\sqrt{m_M L_M} = 2.0$.
- Update: $w_n = X_n + \sqrt{\delta/2}\,M^{-1/2}\xi_n$, $p_n = \mathrm{prox}^M_{(\delta/2)f}(w_n)$, $X_{n+1} = 2p_n - X_n$.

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
- Exact posterior-mean recovery against $\mu_{\mathrm{exact}} = H^{-1}h_{\mathrm{data}}$.
- Calibrated marginal std matching exact $\sigma_{\mathrm{exact}}$, multi-chain $\max\hat{R} \le 1.05$, and exact 2D FFT power spectrum $1/\hat{H}(k)$ across low/mid/high bands.
