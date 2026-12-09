"""Oracle Algorithm 1 Picard P-IMLA_lambda sampler with M-Moreau envelope."""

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
    n_iters: int = 250,
    seeds: Sequence[int] | None = None,
    lam: float = 5e-3,
) -> dict[str, object]:
    """Run Algorithm 1 Picard P-IMLA_lam with M-norm Moreau envelope g^{lam, M}."""
    if n_chains < 1:
        raise ValueError(f"n_chains must be >= 1, got {n_chains}")
    if n_iters < 16:
        raise ValueError(f"n_iters must be >= 16, got {n_iters}")
    if lam <= 0.0:
        raise ValueError(f"lam must be > 0, got {lam}")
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
        delta = 2.0 / math.sqrt(m_M * (L_M + 1.0 / lam))
    tau = 0.5 * delta
    sqrt_tau = math.sqrt(tau)

    gens = []
    for s in seed_list:
        g = torch.Generator(device=dev)
        g.manual_seed(s)
        gens.append(g)

    X = torch.zeros((n_chains, n, n), device=dev, dtype=dt)
    sum_x = torch.zeros((n_chains, n, n), device=dev, dtype=torch.float64)
    sum_x2 = torch.zeros((n_chains, n, n), device=dev, dtype=torch.float64)

    sample_iters = set(np.linspace(n_iters // 2 + 1, n_iters, 16, dtype=int).tolist())
    draws: list[np.ndarray] = []

    if ops.rho_tv == 0.0:
        inv_denom = 1.0 / (tau * ops.H_hat + ops.M_hat)
        for it in range(1, n_iters + 1):
            xi = torch.stack(
                [torch.randn((n, n), generator=g, device=dev, dtype=dt) for g in gens],
                dim=0,
            )
            w = X + sqrt_tau * torch.fft.irfft2(ops.M_inv_sqrt_hat * torch.fft.rfft2(xi), s=(n, n))
            rhs_hat = tau * h_data_hat[None] + ops.M_hat * torch.fft.rfft2(w)
            p = torch.fft.irfft2(inv_denom * rhs_hat, s=(n, n))
            X = 2.0 * p - X
            x64 = X.to(torch.float64)
            sum_x += x64
            sum_x2 += x64 * x64
            if it in sample_iters:
                draws.append(x64.cpu().numpy().copy())
    else:
        k_p = 45
        k_in = 10
        inv_lam = 1.0 / lam
        inv_p_denom = 1.0 / (tau * ops.H_hat + (1.0 + tau * inv_lam) * ops.M_hat)
        inv_lam_M_hat = inv_lam * ops.M_hat
        rho_a = max(1e-12, (10.0 / 3.0) * ops.rho_tv * inv_lam)
        inv_admm_denom = 1.0 / (inv_lam_M_hat + rho_a * ops.dtd_hat)
        thresh = ops.rho_tv / rho_a

        p = torch.zeros((n_chains, n, n), device=dev, dtype=dt)
        z_admm = torch.zeros((n_chains, 2, n, n), device=dev, dtype=dt)
        nu_admm = torch.zeros((n_chains, 2, n, n), device=dev, dtype=dt)

        for it in range(1, n_iters + 1):
            xi = torch.stack(
                [torch.randn((n, n), generator=g, device=dev, dtype=dt) for g in gens],
                dim=0,
            )
            w = X + sqrt_tau * torch.fft.irfft2(ops.M_inv_sqrt_hat * torch.fft.rfft2(xi), s=(n, n))
            rhs_p_base = tau * h_data_hat[None] + ops.M_hat * torch.fft.rfft2(w)

            for _ in range(k_p):
                rhs_in_base = inv_lam_M_hat * torch.fft.rfft2(p)
                for _ in range(k_in):
                    rhs_in = rhs_in_base + rho_a * torch.fft.rfft2(ops.div_DT(z_admm - nu_admm))
                    u_admm = torch.fft.irfft2(inv_admm_denom * rhs_in, s=(n, n))
                    du = ops.grad_D(u_admm)
                    z_admm = soft_threshold(du + nu_admm, thresh)
                    nu_admm = nu_admm + (du - z_admm)
                rhs_p = rhs_p_base + (tau * inv_lam) * ops.M_hat * torch.fft.rfft2(u_admm)
                p_new = torch.fft.irfft2(inv_p_denom * rhs_p, s=(n, n))
                if float(torch.max(torch.abs(p_new - p))) < 1e-6:
                    p = p_new
                    break
                p = p_new

            X = 2.0 * p - X
            x64 = X.to(torch.float64)
            sum_x += x64
            sum_x2 += x64 * x64
            if it in sample_iters:
                draws.append(x64.cpu().numpy().copy())

    samples = np.stack(draws, axis=1).astype(np.float64)
    return {
        "sum_x": sum_x.cpu().numpy().astype(np.float64),
        "sum_x2": sum_x2.cpu().numpy().astype(np.float64),
        "samples": samples,
        "n_iters": int(n_iters),
    }
