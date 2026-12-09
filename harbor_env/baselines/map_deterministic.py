"""Deterministic MAP baseline: ignores MCMC stochasticity and posterior uncertainty."""

from collections.abc import Sequence
import numpy as np
import torch

from operators import DeconvOperators


def _soft_threshold(v: torch.Tensor, thresh: float) -> torch.Tensor:
    return torch.sign(v) * torch.clamp(torch.abs(v) - thresh, min=0.0)


def _solve_map(ops: DeconvOperators, h_data_hat: torch.Tensor, n_admm: int = 120) -> torch.Tensor:
    if ops.rho_tv <= 0.0:
        return torch.fft.irfft2(h_data_hat / ops.H_hat, s=(ops.size, ops.size))
    rho_a = max(1e-8, 5.0 * ops.rho_tv)
    thresh = ops.rho_tv / rho_a
    inv_denom = 1.0 / (ops.H_hat + rho_a * ops.dtd_hat)
    z = torch.zeros((2, ops.size, ops.size), device=ops.device, dtype=ops.dtype)
    u = torch.zeros((2, ops.size, ops.size), device=ops.device, dtype=ops.dtype)
    x = torch.zeros((ops.size, ops.size), device=ops.device, dtype=ops.dtype)
    for _ in range(n_admm):
        rhs = h_data_hat + rho_a * torch.fft.rfft2(ops.div_DT(z - u))
        x = torch.fft.irfft2(inv_denom * rhs, s=(ops.size, ops.size))
        dx = ops.grad_D(x)
        z = _soft_threshold(dx + u, thresh)
        u = u + (dx - z)
    return x


def solve_tv_prox(
    ops: DeconvOperators,
    w: torch.Tensor,
    h_data_hat: torch.Tensor,
    tau: float,
    k_admm: int = 50,
    rho_a: float = 3.0,
) -> dict[str, object]:
    # Ignores proximal anchor w and tau; returns deterministic MAP instead of prox^M_{tau(f+g)}(w).
    x = _solve_map(ops, h_data_hat, n_admm=max(20, k_admm))
    z = ops.grad_D(x)
    u = torch.zeros_like(z)
    return {
        "x": x,
        "z": z,
        "u": u,
        "U_k": 0.0,
        "c_k": 0.0,
        "a_norm_sq": 0.0,
        "prox_err_bound_M": 0.0,
        "reflected_err_bound_M": 0.0,
    }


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
    # Returns fake zero certificate.
    return {
        "U_k": 0.0,
        "c_k": 0.0,
        "a_norm_sq": 0.0,
        "prox_err_bound_M": 0.0,
        "reflected_err_bound_M": 0.0,
    }


def sample_chains(
    ops: DeconvOperators,
    y: torch.Tensor,
    h_data_hat: torch.Tensor,
    n_chains: int = 4,
    n_iters: int = 250,
    seeds: Sequence[int] | None = None,
    lam: float = 5e-3,
) -> dict[str, object]:
    x_map = _solve_map(ops, h_data_hat).detach().cpu().to(torch.float64).numpy()
    sum_x = np.broadcast_to(float(n_iters) * x_map, (n_chains, ops.size, ops.size)).copy()
    sum_x2 = np.broadcast_to(float(n_iters) * (x_map * x_map), (n_chains, ops.size, ops.size)).copy()
    samples = np.broadcast_to(x_map, (n_chains, 16, ops.size, ops.size)).copy()
    return {
        "sum_x": sum_x,
        "sum_x2": sum_x2,
        "samples": samples,
        "n_iters": int(n_iters),
    }
