# Train 03: Fourier-ADMM Proximal Solver & Proposition 16 Certificate $U_K$

Implement `solve_tv_prox` for $\mathrm{prox}^M_{\tau(f+g)}(w)$ and `compute_jp_certificate` for the Appendix B.1 Proposition 16 primal-dual inner-error certificate $U_K$ in `/app/sampler.py`.

## Problem Formulation
- Objective: $J_w(x) = f(x) + \frac{1}{2\tau}\|x - w\|_M^2 + \rho_{\mathrm{TV}}\|Dx\|_1$, where $f(x) = \frac{1}{2}x^\top H x - h_{\mathrm{data}}^\top x$.
- 2-block Fourier-ADMM: $x$-update via $(\hat{H} + \tau^{-1}\hat{M} + \rho_a \widehat{D^\top D})^{-1}(\hat{h}_{\mathrm{data}} + \tau^{-1}\hat{M}\hat{w} + \rho_a \widehat{D^\top(z - u)})$, soft-threshold $z$-update with threshold $\rho_{\mathrm{TV}}/\rho_a$, dual update $u \leftarrow u + (Dx - z)$.
- Prop. 16 certificate (Eq. 41-42): box-project dual $y_K = \mathrm{clip}(\rho_a u_K, -\rho_{\mathrm{TV}}, \rho_{\mathrm{TV}})$, residual $a_K = \nabla F_w(x_K) + D^\top y_K$, complementarity $c_K = \rho_{\mathrm{TV}}\|Dx_K\|_1 - \langle y_K, Dx_K\rangle$, $\mu_{\mathrm{prox}} = m_M + \tau^{-1}$, $U_K = c_K + \|a_K\|_{M^{-1}}^2 / (2\mu_{\mathrm{prox}})$.

## Workspace Files (`/app`)
- `operators.py` (`DeconvOperators`): Fourier-diagonal forward operator $A$, Hessian $H$, preconditioner $M$ (`M_hat`, `M_inv_sqrt_hat`, `m_M`, `L_M`, `apply_M`, `apply_M_inv`, `apply_M_inv_sqrt`), periodic finite-difference gradient `grad_D` and adjoint divergence `div_DT` (with Fourier eigenvalues `dtd_hat` of $D^\top D$), observation generator `make_observation`, and potential evaluators.
- `metrics.py`: diagnostic helpers for SSE, posterior spread $\langle\hat{\sigma}\rangle$, and per-pixel $\hat{R}$.
- `sampler.py`: stub file to implement.

## Required Implementation
Edit `/app/sampler.py` to implement:
- `compute_jp_certificate(ops, x_k, z_k, u_k, w, h_data_hat, tau, rho_a) -> dict[str, float]` returning `"U_k"`, `"c_k"`, `"a_norm_sq"`, `"prox_err_bound_M"`, `"reflected_err_bound_M"`.
- `solve_tv_prox(ops, w, h_data_hat, tau, k_admm=50, rho_a=3.0) -> dict[str, object]` returning `"x"`, `"z"`, `"u"`, and the certificate fields above.

## Evaluation Criteria
- Exact match of `compute_jp_certificate` against Eq. (41)-(42) for both $M=H$ and $M\neq H$, including box-projection when $\rho_a u_K$ exceeds $\rho_{\mathrm{TV}}$.
- Proposition 16 inequalities $0 \le J_w(x_K) - J_w(p) \le U_K$ and $\|x_K - p\|_M \le \sqrt{2 U_K / \mu_{\mathrm{prox}}}$ verified across $K=5, 15, 50, 150$.
