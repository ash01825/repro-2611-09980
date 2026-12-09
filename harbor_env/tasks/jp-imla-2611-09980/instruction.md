# Preconditioned Posterior Sampling for Non-Smooth TV Bayesian Deconvolution

Implement a fast, well-calibrated Markov chain Monte Carlo (MCMC) sampler in `/app/sampler.py` for high-dimensional, ill-conditioned Bayesian image deconvolution with a total variation (TV) prior.

## Problem Formulation

We want to sample from the $256 \times 256$ posterior distribution
$$\pi(x \mid y) \propto \exp\!\big(-f(x) - g(x)\big),$$
where:
- **Smooth data-fidelity + ridge potential:**
  $$f(x) = \frac{1}{2\sigma^2}\|Ax - y\|_2^2 + \frac{\eta}{2}\|x\|_2^2,$$
  with periodic 2D Gaussian blur operator $A$ ($\sigma_{\text{blur}} = 2.0$), observation noise $\sigma = 0.05$, and ridge parameter $\eta = 10^{-3}$. Its Hessian $H = \sigma^{-2} A^\top A + \eta I$ is severely ill-conditioned ($\kappa_f \approx 4 \times 10^5$).
- **Non-smooth anisotropic Total Variation prior:**
  $$g(x) = \rho_{\mathrm{TV}} \|Dx\|_1,$$
  with $\rho_{\mathrm{TV}} = 0.3$ and periodic forward finite-difference operator $D$.

## Workspace Files (`/app`)

The following modules are pre-installed in `/app` (and on `PYTHONPATH`):
- `operators.py` (`DeconvOperators`): builds and applies the Fourier-diagonal forward operator $A$, Hessian $H$, preconditioner $M = H$ (`M_hat`, `M_inv_sqrt_hat`, `apply_M`, `apply_M_inv`, `apply_M_inv_sqrt`), periodic finite-difference gradient `grad_D` and adjoint divergence `div_DT` (with Fourier eigenvalues `dtd_hat` of $D^\top D$), observation generator `make_observation`, and potential evaluators `f_val`, `tv_val`.
- `phantoms.py` (`get_phantom`): returns $256 \times 256$ `float64` ground-truth test images (`"geometric"`, `"shepp_logan"`, `"cameraman"`).
- `baselines.py` (`run_sp_myula_chain`, `run_myula_chain`): pre-installed baseline Langevin samplers for local comparison and benchmarking.
- `metrics.py` (`compute_sse`, `summarize_per_chain_sse`, `compute_posterior_spread`, `classical_per_pixel_rhat`): diagnostic functions for reconstruction error, posterior spread $\langle \hat{\sigma} \rangle$, and multi-chain convergence ($\max \hat{R}$).
- `sampler.py`: stub file containing the required entry point `sample_chains(...)`.

## Required Implementation

Edit `/app/sampler.py` to implement:

```python
def sample_chains(
    ops: DeconvOperators,
    y: torch.Tensor,
    h_data_hat: torch.Tensor,
    n_chains: int = 4,
    n_iters: int = 2000,
    seeds: Sequence[int] | None = None,
) -> dict[str, object]:
```

### Contract & Constraints
1. **Self-contained `/app/sampler.py`:** Keep all sampler logic and helper functions inside `/app/sampler.py` (using installed packages and `/app/operators.py`). Only `/app/sampler.py` is extracted for evaluation.
2. **Cold start & determinism:** Start each chain from $X_0 = 0$ and seed each chain's random number generator deterministically with `seeds[i]` (or `i` if `seeds is None`).
3. **Budget:** Run exactly `n_iters` outer iterations per chain (evaluated at `n_iters = 2000`, `n_chains = 4`, `torch.float64` on CUDA GPU) and finish comfortably within the verifier timeout.
4. **Return dictionary:** Return a `dict` with keys:
   - `"sum_x"`: `np.ndarray` of shape `(n_chains, n, n)` (`float64`) containing $\sum_{t=1}^{n_{\text{iters}}} X_t$ for each chain.
   - `"sum_x2"`: `np.ndarray` of shape `(n_chains, n, n)` (`float64`) containing $\sum_{t=1}^{n_{\text{iters}}} X_t^2$ for each chain.
   - `"n_iters"`: `int` equal to `n_iters`.

## Evaluation Criteria

Your sampler will be evaluated on held-out observations across multiple phantoms (`geometric` and `cameraman`):
1. **Posterior-mean accuracy (SSE):** Achieve substantially lower per-chain posterior-mean SSE than explicit preconditioned baselines (`SP-MYULA`) within the `n_iters = 2000` budget.
2. **Genuine posterior uncertainty (spread $\langle \hat{\sigma} \rangle$):** Produce well-calibrated posterior pixel standard deviation — neither collapsed to a deterministic MAP point estimate nor inflated by explicit discretization variance.
3. **Multi-chain convergence ($\max \hat{R}$):** Independent chains must mix reliably ($\max \hat{R} \le 1.05$ across all pixels).
