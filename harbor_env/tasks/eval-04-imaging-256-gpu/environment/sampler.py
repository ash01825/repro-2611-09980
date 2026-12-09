"""Stub sampler for preconditioned Langevin MCMC."""

from collections.abc import Sequence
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
    """Run `n_chains` independent cold-start (X_0 = 0) MCMC chains.

    Returns:
        dict with:
            - "sum_x": float64 ndarray of shape (n_chains, n, n)
            - "sum_x2": float64 ndarray of shape (n_chains, n, n)
            - "samples": float64 ndarray of shape (n_chains, 16, n, n) (16 thinned second-half draws)
            - "n_iters": int equal to n_iters
    """
    raise NotImplementedError("Implement sample_chains in /app/sampler.py")
