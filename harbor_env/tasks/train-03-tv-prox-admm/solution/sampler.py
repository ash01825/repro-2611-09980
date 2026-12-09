"""Oracle Fourier-ADMM solver for prox^M_{tau(f+g)} and Prop. 16 primal-dual certificate U_K."""

import math
import torch

from operators import DeconvOperators


def soft_threshold(v: torch.Tensor, thresh: float) -> torch.Tensor:
    return torch.sign(v) * torch.clamp(torch.abs(v) - thresh, min=0.0)


def compute_jp_certificate(
    ops: DeconvOperators,
    x_k: torch.Tensor,
    z_k: torch.Tensor,
    u_k: torch.Tensor,
    w: torch.Tensor,
    h_data_hat: torch.Tensor,
    tau: float,
    rho_a: float,
) -> dict[str, float]:
    """Primal-dual inner-error certificate U_K from Appendix B.1 Prop. 16 Eq. (41)-(42)."""
    y_k = torch.clamp(rho_a * u_k, -ops.rho_tv, ops.rho_tv)
    dx_k = ops.grad_D(x_k)
    h_data = torch.fft.irfft2(h_data_hat, s=(ops.size, ops.size))
    grad_F = ops.apply_H(x_k) - h_data + (1.0 / tau) * ops.apply_M(x_k - w)
    a_k = grad_F + ops.div_DT(y_k)
    c_k = float(ops.rho_tv * torch.sum(torch.abs(dx_k)) - torch.sum(y_k * dx_k))
    mu_prox = ops.m_M + 1.0 / tau
    a_norm_sq = ops.m_inv_norm_sq(a_k)
    U_k = max(0.0, c_k + a_norm_sq / (2.0 * mu_prox))
    prox_err_bound = math.sqrt(2.0 * U_k / mu_prox)
    reflected_err_bound = 2.0 * prox_err_bound
    return {
        "U_k": float(U_k),
        "c_k": float(c_k),
        "a_norm_sq": float(a_norm_sq),
        "prox_err_bound_M": float(prox_err_bound),
        "reflected_err_bound_M": float(reflected_err_bound),
    }


def solve_tv_prox(
    ops: DeconvOperators,
    w: torch.Tensor,
    h_data_hat: torch.Tensor,
    tau: float,
    k_admm: int = 50,
    rho_a: float = 3.0,
) -> dict[str, object]:
    """Solve prox^M_{tau(f+g)}(w) via 2-block Fourier-ADMM and return Prop. 16 certificate."""
    dev = ops.device
    dt = ops.dtype
    n = ops.size
    thresh = ops.rho_tv / rho_a
    inv_denom = 1.0 / (ops.H_hat + (1.0 / tau) * ops.M_hat + rho_a * ops.dtd_hat)
    rhs_base_hat = h_data_hat + (1.0 / tau) * ops.M_hat * torch.fft.rfft2(w)

    x_k = w.clone()
    z_k = torch.zeros((2, n, n), device=dev, dtype=dt)
    u_k = torch.zeros((2, n, n), device=dev, dtype=dt)

    for _ in range(k_admm):
        rhs_hat = rhs_base_hat + rho_a * torch.fft.rfft2(ops.div_DT(z_k - u_k))
        x_k = torch.fft.irfft2(inv_denom * rhs_hat, s=(n, n))
        dx_k = ops.grad_D(x_k)
        z_k = soft_threshold(dx_k + u_k, thresh)
        u_k = u_k + (dx_k - z_k)

    cert = compute_jp_certificate(ops, x_k, z_k, u_k, w, h_data_hat, tau, rho_a)
    return {
        "x": x_k,
        "z": z_k,
        "u": u_k,
        **cert,
    }
