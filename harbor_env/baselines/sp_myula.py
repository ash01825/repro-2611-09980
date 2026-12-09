"""SP-MYULA baseline (Appendix C Eq. 45): explicit preconditioned Euler on M-Moreau envelope."""

from collections.abc import Sequence
import math
import numpy as np
import torch

from operators import DeconvOperators


def _soft_threshold(v: torch.Tensor, thresh: float) -> torch.Tensor:
    return torch.sign(v) * torch.clamp(torch.abs(v) - thresh, min=0.0)


def solve_tv_prox(
    ops: DeconvOperators,
    w: torch.Tensor,
    h_data_hat: torch.Tensor,
    tau: float,
    k_admm: int = 50,
    rho_a: float = 3.0,
) -> dict[str, object]:
    # Wrong proximal operator: computes Moreau prox^M_{lam g}(w) ignoring f(x) and tau.
    lam = 5e-3
    inv_denom = 1.0 / ((1.0 / lam) * ops.M_hat + rho_a * ops.dtd_hat)
    rhs_b = (1.0 / lam) * ops.M_hat * torch.fft.rfft2(w)
    z = torch.zeros((2, ops.size, ops.size), device=ops.device, dtype=ops.dtype)
    u = torch.zeros((2, ops.size, ops.size), device=ops.device, dtype=ops.dtype)
    x = w.clone()
    thresh = ops.rho_tv / rho_a
    for _ in range(k_admm):
        rhs = rhs_b + rho_a * torch.fft.rfft2(ops.div_DT(z - u))
        x = torch.fft.irfft2(inv_denom * rhs, s=(ops.size, ops.size))
        dx = ops.grad_D(x)
        z = _soft_threshold(dx + u, thresh)
        u = u + (dx - z)
    return {
        "x": x,
        "z": z,
        "u": u,
        "U_k": 1.0,
        "c_k": 0.0,
        "a_norm_sq": 1.0,
        "prox_err_bound_M": 1.0,
        "reflected_err_bound_M": 2.0,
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
    # Wrong certificate: uses Euclidean norm and fixed mu=1.0 instead of M-norm & m_M + 1/tau.
    y_k = torch.clamp(rho_a * u_k, -ops.rho_tv, ops.rho_tv)
    grad_F = ops.apply_H(x_k) - torch.fft.irfft2(h_data_hat, s=(ops.size, ops.size)) + (1.0 / tau) * (x_k - w)
    a_k = grad_F + ops.div_DT(y_k)
    a_norm_sq = float(torch.sum(a_k * a_k))
    U_k = 0.5 * a_norm_sq
    return {
        "U_k": U_k,
        "c_k": 0.0,
        "a_norm_sq": a_norm_sq,
        "prox_err_bound_M": math.sqrt(2.0 * U_k),
        "reflected_err_bound_M": 2.0 * math.sqrt(2.0 * U_k),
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
    """Run SP-MYULA (explicit Euler on U_lam) for n_iters per chain."""
    dev, dt, n = ops.device, ops.dtype, ops.size
    seed_list = list(range(n_chains)) if seeds is None else [int(s) for s in seeds]

    delta = 9.45e-3
    inv_lam = 1.0 / lam
    sqrt_2delta = math.sqrt(2.0 * delta)
    k_admm = 20 if n <= 64 else 50
    rho_a = 10.0
    thresh = ops.rho_tv / rho_a

    inv_lam_M_hat = inv_lam * ops.M_hat
    inv_denom = 1.0 / (inv_lam_M_hat + rho_a * ops.dtd_hat)
    M_inv_H_hat = ops.H_hat / ops.M_hat
    M_inv_hd_hat = h_data_hat / ops.M_hat

    gens = [torch.Generator(device=dev).manual_seed(s) for s in seed_list]
    X = torch.zeros((n_chains, n, n), device=dev, dtype=dt)
    z_admm = torch.zeros((n_chains, 2, n, n), device=dev, dtype=dt)
    nu_admm = torch.zeros((n_chains, 2, n, n), device=dev, dtype=dt)
    sum_x = torch.zeros((n_chains, n, n), device=dev, dtype=torch.float64)
    sum_x2 = torch.zeros((n_chains, n, n), device=dev, dtype=torch.float64)

    sample_its = set(np.linspace(n_iters // 2 + 1, n_iters, 16, dtype=int).tolist())
    draws = []

    for it in range(1, n_iters + 1):
        if ops.rho_tv > 0.0:
            rhs_base = inv_lam_M_hat * torch.fft.rfft2(X)
            for _ in range(k_admm):
                rhs_hat = rhs_base + rho_a * torch.fft.rfft2(ops.div_DT(z_admm - nu_admm))
                u_cur = torch.fft.irfft2(inv_denom * rhs_hat, s=(n, n))
                du = ops.grad_D(u_cur)
                z_admm = _soft_threshold(du + nu_admm, thresh)
                nu_admm = nu_admm + (du - z_admm)
            prox_grad = inv_lam * (X - u_cur)
        else:
            prox_grad = torch.zeros_like(X)

        grad_f_precond = torch.fft.irfft2(M_inv_H_hat * torch.fft.rfft2(X) - M_inv_hd_hat[None], s=(n, n))
        xi = torch.stack([torch.randn((n, n), generator=g, device=dev, dtype=dt) for g in gens], dim=0)
        noise = sqrt_2delta * torch.fft.irfft2(ops.M_inv_sqrt_hat * torch.fft.rfft2(xi), s=(n, n))
        X = X - delta * (grad_f_precond + prox_grad) + noise

        x64 = X.to(torch.float64)
        sum_x += x64
        sum_x2 += x64 * x64
        if it in sample_its:
            draws.append(x64.cpu().numpy().copy())

    samples = np.stack(draws, axis=1).astype(np.float64)
    return {
        "sum_x": sum_x.cpu().numpy().astype(np.float64),
        "sum_x2": sum_x2.cpu().numpy().astype(np.float64),
        "samples": samples,
        "n_iters": int(n_iters),
    }
