"""Stub Fourier-ADMM proximal solver and Prop. 16 primal-dual certificate."""

import torch

from operators import DeconvOperators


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
    """Compute Prop. 16 primal-dual inner-error certificate U_K (Appendix B.1 Eq. 41-42)."""
    raise NotImplementedError("Implement compute_jp_certificate in /app/sampler.py")


def solve_tv_prox(
    ops: DeconvOperators,
    w: torch.Tensor,
    h_data_hat: torch.Tensor,
    tau: float,
    k_admm: int = 50,
    rho_a: float = 3.0,
) -> dict[str, object]:
    """Solve prox^M_{tau(f+g)}(w) via 2-block Fourier-ADMM and return Prop. 16 certificate."""
    raise NotImplementedError("Implement solve_tv_prox in /app/sampler.py")
