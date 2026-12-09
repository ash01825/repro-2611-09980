"""Stub sampler for preconditioned Bayesian TV deconvolution."""

from collections.abc import Sequence
import numpy as np
import torch

from operators import DeconvOperators


def sample_chains(
    ops: DeconvOperators,
    y: torch.Tensor,
    h_data_hat: torch.Tensor,
    n_chains: int = 4,
    n_iters: int = 2000,
    seeds: Sequence[int] | None = None,
) -> dict[str, object]:
    """Run `n_chains` independent cold-start (X_0 = 0) MCMC chains on 256x256 TV deconvolution.

    Args:
        ops: Pre-built DeconvOperators instance specifying A, H, M, D, and model parameters.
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
    raise NotImplementedError("Implement sample_chains in /app/sampler.py")
