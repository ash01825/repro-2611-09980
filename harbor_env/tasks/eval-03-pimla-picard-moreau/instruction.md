# Eval 03: Algorithm 1 Picard `P-IMLA_λ` with $M$-Moreau Envelope

Implement Algorithm 1 (`P-IMLA_λ` using Picard iteration on the $M$-norm Moreau envelope $U_\lambda = f + g^{\lambda, M}$) in `/app/sampler.py`.

## Problem Formulation
- Compute $\mathrm{prox}^M_{\tau U_\lambda}(w)$ via Eq. (13) / Algorithm 1: inner 2-block ADMM for $u = \mathrm{prox}^M_{\lambda g}(p)$ embedded inside a Picard loop $(\tau \hat{H} + (1 + \tau/\lambda)\hat{M})\hat{p} = \tau \hat{h}_{\mathrm{data}} + \hat{M}\hat{w} + (\tau/\lambda)\hat{M}\hat{u}$.
- Step size: $\delta = 2 / \sqrt{m_M (L_M + 1/\lambda)}$ when $\rho_{\mathrm{TV}} > 0$, or $2 / \sqrt{m_M L_M}$ when $\rho_{\mathrm{TV}} = 0$.
- Signature includes `lam: float = 5e-3`; the sampler must genuinely depend on `lam` ($M$-Moreau parameter).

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
    lam: float = 5e-3,
) -> dict[str, object]:
```

Return `"sum_x"`, `"sum_x2"`, `"samples"` `(n_chains, 16, n, n)`, and `"n_iters"`.

## Evaluation Criteria
- Posterior mean and spread match the Moreau-smoothed reference posterior at both $\lambda = 5 \times 10^{-3}$ and $\lambda = 0.05$.
- TV spectral profile, $\max\hat{R} \le 1.05$, draw-moment consistency, and Gaussian spectral probes at $\rho_{\mathrm{TV}} \in \{0, 10^{-7}\}$.
