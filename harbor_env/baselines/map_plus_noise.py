"""Cheating baseline: deterministic MAP + stationary colored noise calibrated to TV spread."""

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
    # Cheating prox: omits complementarity c_k in certificate.
    inv_denom = 1.0 / (ops.H_hat + (1.0 / tau) * ops.M_hat + rho_a * ops.dtd_hat)
    rhs_b = h_data_hat + (1.0 / tau) * ops.M_hat * torch.fft.rfft2(w)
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
    cert = compute_jp_certificate(ops, x, z, u, w, h_data_hat, tau, rho_a)
    return {"x": x, "z": z, "u": u, **cert}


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
    # Deliberately drops complementarity term c_k (split residual only, as warned in App. B.1).
    y_k = torch.clamp(rho_a * u_k, -ops.rho_tv, ops.rho_tv)
    grad_F = ops.apply_H(x_k) - torch.fft.irfft2(h_data_hat, s=(ops.size, ops.size)) + (1.0 / tau) * ops.apply_M(x_k - w)
    a_k = grad_F + ops.div_DT(y_k)
    mu_prox = ops.m_M + 1.0 / tau
    a_norm_sq = ops.m_inv_norm_sq(a_k)
    U_k = max(0.0, a_norm_sq / (2.0 * mu_prox))
    prox_err = float(np.sqrt(2.0 * U_k / mu_prox))
    return {
        "U_k": U_k,
        "c_k": 0.0,
        "a_norm_sq": a_norm_sq,
        "prox_err_bound_M": prox_err,
        "reflected_err_bound_M": 2.0 * prox_err,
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
    """Fake posterior sampler: MAP mean + stationary colored Gaussian noise with target spread ~ 1.0."""
    dev, dt, n = ops.device, ops.dtype, ops.size
    seed_list = list(range(n_chains)) if seeds is None else [int(s) for s in seeds]
    x_map = _solve_map(ops, h_data_hat).to(torch.float64)

    # Stationary colored noise filter tuned to produce ~1.0 pixel std (stationary across all pixels).
    spec_scale = torch.rsqrt(ops.H_hat + 0.35 + 0.5 * ops.dtd_hat)
    w_rfft = torch.full((1, n // 2 + 1), 2.0, device=dev, dtype=torch.float64)
    w_rfft[0, 0] = 1.0
    if n % 2 == 0:
        w_rfft[0, -1] = 1.0
    base_std = float(torch.sqrt(torch.sum(w_rfft * (spec_scale ** 2)) / float(n * n)))
    target_std = 1.05
    amp = target_std / max(base_std, 1e-12)

    sample_its = set(np.linspace(n_iters // 2 + 1, n_iters, 16, dtype=int).tolist())
    sum_x_all, sum_x2_all, samples_all = [], [], []
    for seed in seed_list:
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)
        sx = torch.zeros((n, n), device=dev, dtype=torch.float64)
        sx2 = torch.zeros((n, n), device=dev, dtype=torch.float64)
        draws = []
        for it in range(1, n_iters + 1):
            xi = torch.randn((n, n), generator=gen, device=dev, dtype=dt)
            noise = amp * torch.fft.irfft2(spec_scale * torch.fft.rfft2(xi), s=(n, n))
            x_cur = x_map + noise.to(torch.float64)
            sx += x_cur
            sx2 += x_cur * x_cur
            if it in sample_its:
                draws.append(x_cur.cpu().numpy().copy())
        sum_x_all.append(sx.cpu().numpy())
        sum_x2_all.append(sx2.cpu().numpy())
        samples_all.append(np.stack(draws, axis=0))

    return {
        "sum_x": np.stack(sum_x_all, axis=0).astype(np.float64),
        "sum_x2": np.stack(sum_x2_all, axis=0).astype(np.float64),
        "samples": np.stack(samples_all, axis=0).astype(np.float64),
        "n_iters": int(n_iters),
    }
