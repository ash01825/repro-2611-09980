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

## Reference notes

These notes were part of the prompt for every model evaluation reported on the dataset card and model card. They give the paper's update equations and the `operators.py` API, so the task is to implement the method correctly, not to derive it.

### `operators.py` API

```python
class DeconvOperators:
    size: int                 # Grid dimension n (images are (n, n))
    sigma_blur: float
    sigma_noise: float
    eta_ridge: float
    rho_tv: float
    device: torch.device
    dtype: torch.dtype
    A_hat: torch.Tensor       # real rfft2 tensor, shape (n, n//2 + 1)
    H_hat: torch.Tensor       # real rfft2 tensor, shape (n, n//2 + 1), eigenvalues of H = A^T A / sigma^2 + eta I
    M_hat: torch.Tensor       # real rfft2 tensor, shape (n, n//2 + 1), preconditioner M
    M_inv_sqrt_hat: torch.Tensor  # real rfft2 tensor, shape (n, n//2 + 1), M^{-1/2}
    dtd_hat: torch.Tensor     # real rfft2 tensor, shape (n, n//2 + 1), eigenvalues of D^T D

    @property
    def m_M(self) -> float: ...   # min_k (H_hat / M_hat) as Python float
    @property
    def L_M(self) -> float: ...   # max_k (H_hat / M_hat) as Python float

    def apply_A(self, x: torch.Tensor) -> torch.Tensor: ...
    def apply_H(self, x: torch.Tensor) -> torch.Tensor: ...
    def apply_M(self, x: torch.Tensor) -> torch.Tensor: ...
    def apply_M_inv(self, x: torch.Tensor) -> torch.Tensor: ...
    def apply_M_inv_sqrt(self, xi: torch.Tensor) -> torch.Tensor: ...

    @staticmethod
    def grad_D(x: torch.Tensor) -> torch.Tensor: ...   # (..., n, n) -> (..., 2, n, n)
    @staticmethod
    def div_DT(p: torch.Tensor) -> torch.Tensor: ...   # (..., 2, n, n) -> (..., n, n), adjoint +D^T

    def f_val(self, x: torch.Tensor, y: torch.Tensor) -> float: ...
    def tv_val(self, x: torch.Tensor) -> float: ...
    def m_norm_sq(self, v: torch.Tensor) -> float: ...
    def m_inv_norm_sq(self, v: torch.Tensor) -> float: ...
```

### API and shape notes (`operators.py`)
- Scalar fields `ops.m_M`, `ops.L_M`, `ops.rho_tv`, `ops.sigma_noise`, `ops.eta_ridge` are Python `float`s (`ops.size` is `int`). Use `math` functions on Python scalars, not tensor ops.
- Spectral fields `ops.A_hat`, `ops.H_hat`, `ops.M_hat`, `ops.M_inv_sqrt_hat`, `ops.dtd_hat`, and `h_data_hat` are real 2D Fourier (`rfft2`) tensors of shape `(n, n // 2 + 1)`. Transform spatial tensors to frequency space with 2D real FFT before elementwise multiplication (never matrix multiplication), and transform back to spatial `(..., n, n)` with explicit output shape `(n, n)`. `DeconvOperators` exposes `M_hat` and `M_inv_sqrt_hat` (no `M_inv_hat` attribute).
- `ops.grad_D` maps `(..., n, n)` to `(..., 2, n, n)`; `ops.div_DT` maps `(..., 2, n, n)` to `(..., n, n)` and is the exact adjoint $+D^\top$.
- `ops.f_val` and `ops.tv_val` return Python `float`s (no autograd).
- Seed each chain deterministically with a per-chain PyTorch generator for Gaussian noise draws (initialization tensors do not accept a generator).
- Thinned draws `"samples"` of shape `(n_chains, 16, n, n)` must come from 16 evenly spaced 1-based iterations across `[n_iters // 2 + 1, n_iters]`.

### Mathematical reference (Wang & Lu, 2026)
- Smooth P-IMLA (Eq. 9 & Theorem 2, $\rho_{\mathrm{TV}} = 0$):
  $\delta = 2 / \sqrt{m_M L_M}$, $\tau = \delta / 2$, $w_n = X_n + \sqrt{\tau}\,M^{-1/2}\xi_n$,
  $\hat{p}_n = (\tau \hat{h}_{\mathrm{data}} + \hat{M}\hat{w}_n) / (\tau \hat{H} + \hat{M})$, $X_{n+1} = 2 p_n - X_n$.
- Non-smooth TV prox $\mathrm{prox}^M_{\tau(f+g)}(w)$ via 2-block Fourier-ADMM (penalty $\rho_a > 0$, threshold $\rho_{\mathrm{TV}}/\rho_a$):
  $x$-step: $(\hat{H} + \tau^{-1}\hat{M} + \rho_a \widehat{D^\top D})^{-1}(\hat{h}_{\mathrm{data}} + \tau^{-1}\hat{M}\hat{w} + \rho_a \widehat{D^\top(z - u)})$;
  $z$-step: elementwise soft-threshold of $Dx + u$ by $\rho_{\mathrm{TV}}/\rho_a$;
  $u$-step: $u + (Dx - z)$.
- Prop. 16 certificate $U_K$: $y_K = \mathrm{clip}(\rho_a u_K, -\rho_{\mathrm{TV}}, \rho_{\mathrm{TV}})$, $a_K = H x_K - h_{\mathrm{data}} + \tau^{-1} M(x_K - w) + D^\top y_K$,
  $c_K = \rho_{\mathrm{TV}}\|Dx_K\|_1 - \langle y_K, Dx_K\rangle$, $\mu_{\mathrm{prox}} = m_M + \tau^{-1}$, $U_K = \max(0, c_K + \|a_K\|_{M^{-1}}^2 / (2\mu_{\mathrm{prox}}))$.
- JP-IMLA ($\rho_{\mathrm{TV}} > 0$): always compute $\delta$ and $\tau = \delta / 2$ inside `sample_chains`, branching cleanly on $\rho_{\mathrm{TV}} = 0$ vs $\rho_{\mathrm{TV}} > 0$. For $\rho_{\mathrm{TV}} > 0$, use Moreau-calibrated $\delta = 2 / \sqrt{m_M (L_M + 1/\lambda)}$ with $\lambda = 5\times 10^{-3}$, batched warm-started inner ADMM over `(n_chains, n, n)` with dual variables of shape `(n_chains, 2, n, n)`, penalty $\rho_a = 5\,\rho_{\mathrm{TV}}$, and reflection $X_{n+1} = 2 p_n - X_n$.
