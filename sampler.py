"""JP-IMLA sampler (Section 3 & Appendix B, Algorithm with K=12 ADMM steps)."""

import math
import time
from typing import Sequence
import numpy as np
import torch

try:
    from config import JP_CHECKPOINTS
except ImportError:
    JP_CHECKPOINTS = (10, 20, 50, 100, 200, 500, 1000, 2000)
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
    """Primal-dual inner-error certificate U_K from Appendix B.1 Eq. (41)-(42)."""
    y_k = torch.clamp(rho_a * u_k, -ops.rho_tv, ops.rho_tv)
    dx_k = ops.grad_D(x_k)
    grad_F = ops.apply_H(x_k) - torch.fft.irfft2(h_data_hat, s=(ops.size, ops.size)) + (1.0 / tau) * ops.apply_M(x_k - w)
    a_k = grad_F + ops.div_DT(y_k)
    c_k = float(ops.rho_tv * torch.sum(torch.abs(dx_k)) - torch.sum(y_k * dx_k))
    mu_prox = ops.m_M + 1.0 / tau
    a_norm_sq = ops.m_inv_norm_sq(a_k)
    U_k = max(0.0, c_k + a_norm_sq / (2.0 * mu_prox))
    prox_err_bound = math.sqrt(2.0 * U_k / mu_prox)
    reflected_err_bound = 2.0 * prox_err_bound
    return {
        "U_k": U_k,
        "c_k": c_k,
        "a_norm_sq": a_norm_sq,
        "prox_err_bound_M": prox_err_bound,
        "reflected_err_bound_M": reflected_err_bound,
    }


def run_jp_imla_chain(
    ops: DeconvOperators,
    x_gt: torch.Tensor | None,
    y: torch.Tensor,
    h_data_hat: torch.Tensor,
    n_iters: int = 2000,
    delta: float = 0.141,
    k_admm: int = 12,
    rho_a: float = 3.0,
    seed: int = 0,
    checkpoints: tuple[int, ...] = JP_CHECKPOINTS,
    scalar_stride: int = 1,
) -> dict[str, object]:
    """Run one cold-start (X_0 = 0) chain of JP-IMLA on 256x256 TV deconvolution."""
    dev = ops.device
    dt = ops.dtype
    n = ops.size
    tau = 0.5 * delta
    sqrt_tau = math.sqrt(tau)
    thresh = ops.rho_tv / rho_a

    # Precomputed Fourier denominator for (H + (1/tau)M + rho_a D^T D) for general M > 0
    inv_denom = 1.0 / (ops.H_hat + (1.0 / tau) * ops.M_hat + rho_a * ops.dtd_hat)
    inv_tau_M_hat = (1.0 / tau) * ops.M_hat

    # High-frequency mask |k| > n/4 on rfft2 grid for scalar observable tracking (App. D.2/D.3)
    ky_idx = torch.fft.fftfreq(n, device=dev, dtype=torch.float64) * n
    kx_idx = torch.fft.rfftfreq(n, device=dev, dtype=torch.float64) * n
    k_rad = torch.sqrt(ky_idx[:, None] ** 2 + kx_idx[None, :] ** 2)
    hf_mask = k_rad > (n / 4.0)
    # Account for rfft2 conjugate symmetry weights (1 for kx=0 and kx=n/2, 2 for interior kx)
    rfft_weights = torch.full((1, n // 2 + 1), 2.0, device=dev, dtype=torch.float64)
    rfft_weights[0, 0] = 1.0
    if n % 2 == 0:
        rfft_weights[0, -1] = 1.0
    d_float = float(n * n)

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    X = torch.zeros((n, n), device=dev, dtype=dt)
    x_admm = torch.zeros((n, n), device=dev, dtype=dt)
    z_admm = torch.zeros((2, n, n), device=dev, dtype=dt)
    u_admm = torch.zeros((2, n, n), device=dev, dtype=dt)

    # Always accumulate running moments in float64 to avoid precision loss
    sum_x = torch.zeros((n, n), device=dev, dtype=torch.float64)
    sum_x2 = torch.zeros((n, n), device=dev, dtype=torch.float64)

    ckpt_set = set(checkpoints)
    ckpt_sse: dict[int, float] = {}
    scalars: dict[str, list[float]] = {
        "energy": [],
        "tv": [],
        "hf_energy": [],
        "spatial_mean": [],
    }

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    for it in range(1, n_iters + 1):
        xi = torch.randn((n, n), generator=gen, device=dev, dtype=dt)
        w = X + sqrt_tau * torch.fft.irfft2(ops.M_inv_sqrt_hat * torch.fft.rfft2(xi), s=(n, n))
        rhs_base_hat = h_data_hat + inv_tau_M_hat * torch.fft.rfft2(w)

        for _ in range(k_admm):
            rhs_hat = rhs_base_hat + rho_a * torch.fft.rfft2(ops.div_DT(z_admm - u_admm))
            x_admm = torch.fft.irfft2(inv_denom * rhs_hat, s=(n, n))
            dx_admm = ops.grad_D(x_admm)
            z_admm = soft_threshold(dx_admm + u_admm, thresh)
            u_admm = u_admm + (dx_admm - z_admm)

        X = 2.0 * x_admm - X

        x64 = X.to(torch.float64)
        sum_x += x64
        sum_x2 += x64 * x64

        if it in ckpt_set and x_gt is not None:
            mean_now = sum_x / float(it)
            diff = mean_now - x_gt.to(torch.float64)
            ckpt_sse[it] = float(torch.sum(diff * diff))

        if it % scalar_stride == 0:
            tv_v = ops.tv_val(X)
            f_v = ops.f_val(X, y)
            x_hat_full = torch.fft.rfft2(x64)
            # Parseval norm of X_hat / d: sum(|X_hat|^2 * weight) / d^2
            hf_v = float(torch.sum((x_hat_full.real ** 2 + x_hat_full.imag ** 2) * rfft_weights * hf_mask) / (d_float * d_float))
            scalars["energy"].append(f_v + tv_v)
            scalars["tv"].append(tv_v)
            scalars["hf_energy"].append(hf_v)
            scalars["spatial_mean"].append(float(torch.mean(x64)))

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = time.perf_counter() - t0

    return {
        "method": "JP-IMLA",
        "seed": seed,
        "n_iters": n_iters,
        "elapsed_sec": elapsed,
        "sum_x": sum_x.cpu().numpy(),
        "sum_x2": sum_x2.cpu().numpy(),
        "ckpt_sse": ckpt_sse,
        "scalars": scalars,
    }


def sample_chains(
    ops: DeconvOperators,
    y: torch.Tensor,
    h_data_hat: torch.Tensor,
    n_chains: int = 4,
    n_iters: int = 2000,
    seeds: Sequence[int] | None = None,
) -> dict[str, object]:
    """Run `n_chains` independent cold-start (X_0 = 0) chains on 256x256 TV deconvolution.

    Args:
        ops: Pre-built DeconvOperators instance specifying A, H, M, D, and parameters.
        y: Observed blurred + noisy 2D image tensor of shape (n, n).
        h_data_hat: Precomputed rfft2(A^T y / sigma_noise^2) of shape (n, n // 2 + 1).
        n_chains: Number of independent Markov chains to run.
        n_iters: Number of outer sampling iterations per chain.
        seeds: Optional sequence of integer RNG seeds (length n_chains).

    Returns:
        Dictionary containing:
            - "sum_x": float64 ndarray of shape (n_chains, n, n)
            - "sum_x2": float64 ndarray of shape (n_chains, n, n)
            - "n_iters": int equal to n_iters
    """
    if n_chains < 1:
        raise ValueError(f"n_chains must be >= 1, got {n_chains}")
    if n_iters < 1:
        raise ValueError(f"n_iters must be >= 1, got {n_iters}")
    if seeds is None:
        seed_list = list(range(n_chains))
    else:
        seed_list = [int(s) for s in seeds]
        if len(seed_list) != n_chains:
            raise ValueError(f"Expected {n_chains} seeds, got {len(seed_list)}")

    sum_x_list = []
    sum_x2_list = []
    for seed in seed_list:
        out = run_jp_imla_chain(
            ops=ops,
            x_gt=None,
            y=y,
            h_data_hat=h_data_hat,
            n_iters=n_iters,
            delta=0.141,
            k_admm=12,
            rho_a=3.0,
            seed=seed,
            checkpoints=(),
            scalar_stride=n_iters + 1,
        )
        sum_x_list.append(out["sum_x"])
        sum_x2_list.append(out["sum_x2"])

    return {
        "sum_x": np.stack(sum_x_list, axis=0).astype(np.float64),
        "sum_x2": np.stack(sum_x2_list, axis=0).astype(np.float64),
        "n_iters": int(n_iters),
    }
