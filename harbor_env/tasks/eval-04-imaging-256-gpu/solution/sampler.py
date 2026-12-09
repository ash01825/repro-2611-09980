"""Oracle JP-IMLA sampler for 256x256 TV deconvolution (Section 3 & Appendix B)."""

from collections.abc import Sequence
import math
import numpy as np
import torch

from operators import DeconvOperators


def soft_threshold(v: torch.Tensor, thresh: float) -> torch.Tensor:
    return torch.sign(v) * torch.clamp(torch.abs(v) - thresh, min=0.0)


def sample_chains(
    ops: DeconvOperators,
    y: torch.Tensor,
    h_data_hat: torch.Tensor,
    n_chains: int = 4,
    n_iters: int = 2000,
    seeds: Sequence[int] | None = None,
) -> dict[str, object]:
    """Run `n_chains` independent cold-start (X_0 = 0) JP-IMLA chains."""
    if n_chains < 1:
        raise ValueError(f"n_chains must be >= 1, got {n_chains}")
    if n_iters < 16:
        raise ValueError(f"n_iters must be >= 16, got {n_iters}")
    if seeds is None:
        seed_list = list(range(n_chains))
    else:
        seed_list = [int(s) for s in seeds]
        if len(seed_list) != n_chains:
            raise ValueError(f"Expected {n_chains} seeds, got {len(seed_list)}")

    dev = ops.device
    dt = ops.dtype
    n = ops.size

    m_M = ops.m_M
    L_M = ops.L_M
    if ops.rho_tv == 0.0:
        delta = 2.0 / math.sqrt(m_M * L_M)
    else:
        delta = 2.0 / math.sqrt(m_M * (L_M + 200.0))
    tau = 0.5 * delta
    sqrt_tau = math.sqrt(tau)

    sample_iters = set(np.linspace(n_iters // 2 + 1, n_iters, 16, dtype=int).tolist())
    sum_x_list: list[np.ndarray] = []
    sum_x2_list: list[np.ndarray] = []
    samples_list: list[np.ndarray] = []

    if ops.rho_tv == 0.0:
        inv_denom = 1.0 / (tau * ops.H_hat + ops.M_hat)
        for seed in seed_list:
            gen = torch.Generator(device=dev)
            gen.manual_seed(seed)
            X = torch.zeros((n, n), device=dev, dtype=dt)
            sum_x = torch.zeros((n, n), device=dev, dtype=torch.float64)
            sum_x2 = torch.zeros((n, n), device=dev, dtype=torch.float64)
            draws: list[np.ndarray] = []
            for it in range(1, n_iters + 1):
                xi = torch.randn((n, n), generator=gen, device=dev, dtype=dt)
                w = X + sqrt_tau * torch.fft.irfft2(ops.M_inv_sqrt_hat * torch.fft.rfft2(xi), s=(n, n))
                p = torch.fft.irfft2(inv_denom * (tau * h_data_hat + ops.M_hat * torch.fft.rfft2(w)), s=(n, n))
                X = 2.0 * p - X
                x64 = X.to(torch.float64)
                sum_x += x64
                sum_x2 += x64 * x64
                if it in sample_iters:
                    draws.append(x64.cpu().numpy().copy())
            sum_x_list.append(sum_x.cpu().numpy())
            sum_x2_list.append(sum_x2.cpu().numpy())
            samples_list.append(np.stack(draws, axis=0))
    else:
        k_admm = 12
        rho_a = 10.0 * ops.rho_tv
        thresh = ops.rho_tv / rho_a
        inv_denom = 1.0 / (ops.H_hat + (1.0 / tau) * ops.M_hat + rho_a * ops.dtd_hat)
        inv_tau_M_hat = (1.0 / tau) * ops.M_hat

        for seed in seed_list:
            gen = torch.Generator(device=dev)
            gen.manual_seed(seed)
            X = torch.zeros((n, n), device=dev, dtype=dt)
            z_admm = torch.zeros((2, n, n), device=dev, dtype=dt)
            u_admm = torch.zeros((2, n, n), device=dev, dtype=dt)
            sum_x = torch.zeros((n, n), device=dev, dtype=torch.float64)
            sum_x2 = torch.zeros((n, n), device=dev, dtype=torch.float64)
            draws = []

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
                if it in sample_iters:
                    draws.append(x64.cpu().numpy().copy())

            sum_x_list.append(sum_x.cpu().numpy())
            sum_x2_list.append(sum_x2.cpu().numpy())
            samples_list.append(np.stack(draws, axis=0))

    return {
        "sum_x": np.stack(sum_x_list, axis=0).astype(np.float64),
        "sum_x2": np.stack(sum_x2_list, axis=0).astype(np.float64),
        "samples": np.stack(samples_list, axis=0).astype(np.float64),
        "n_iters": int(n_iters),
    }
