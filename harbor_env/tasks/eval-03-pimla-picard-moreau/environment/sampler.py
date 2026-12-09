"""Stub sampler for Algorithm 1 Picard P-IMLA_lambda with M-Moreau envelope."""

from collections.abc import Sequence
import torch

from operators import DeconvOperators


def sample_chains(
    ops: DeconvOperators,
    y: torch.Tensor,
    h_data_hat: torch.Tensor,
    n_chains: int = 4,
    n_iters: int = 250,
    seeds: Sequence[int] | None = None,
    lam: float = 5e-3,
) -> dict[str, object]:
    """Run `n_chains` independent cold-start (X_0 = 0) Picard P-IMLA_lam chains.

    Returns:
        dict with:
            - "sum_x": float64 ndarray of shape (n_chains, n, n)
            - "sum_x2": float64 ndarray of shape (n_chains, n, n)
            - "samples": float64 ndarray of shape (n_chains, 16, n, n) (16 thinned second-half draws)
            - "n_iters": int equal to n_iters
    """
    raise NotImplementedError("Implement sample_chains in /app/sampler.py")
