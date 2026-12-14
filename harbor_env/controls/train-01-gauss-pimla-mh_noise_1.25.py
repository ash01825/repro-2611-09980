"""Oracle P-IMLA sampler for smooth Gaussian targets (Eq. 9 & Theorem 2)."""

from collections.abc import Sequence
import math
import numpy as np
import torch

from operators import DeconvOperators


def sample_chains(
    ops: DeconvOperators,
    y: torch.Tensor,
    h_data_hat: torch.Tensor,
    n_chains: int = 4,
    n_iters: int = 250,
    seeds: Sequence[int] | None = None,
) -> dict[str, object]:
    """Run P-IMLA (Eq. 9) with Theorem 2 minimax-optimal step size delta* = 2 / sqrt(m_M * L_M)."""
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
    delta = 2.0 / math.sqrt(m_M * L_M)
    tau = 0.5 * delta
    sqrt_tau = math.sqrt(tau)

    inv_denom = 1.0 / (tau * ops.H_hat + ops.M_hat)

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

    for it in range(1, n_iters + 1):
        xi = torch.stack(
            [torch.randn((n, n), generator=g, device=dev, dtype=dt) for g in gens],
            dim=0,
        )
        w = X + 1.25 * sqrt_tau * torch.fft.irfft2(ops.M_inv_sqrt_hat * torch.fft.rfft2(xi), s=(n, n))
        rhs_hat = tau * h_data_hat[None] + ops.M_hat * torch.fft.rfft2(w)
        p = torch.fft.irfft2(inv_denom * rhs_hat, s=(n, n))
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
