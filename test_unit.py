"""Local unit tests for phantoms, operators, proximal solvers, and diagnostics."""

import math
import numpy as np
import torch

from metrics import (
    classical_per_pixel_rhat,
    compute_posterior_spread,
    compute_psnr,
    rank_normalized_split_rhat_and_ess,
    summarize_per_chain_sse,
)
from operators import DeconvOperators
from phantoms import get_phantom
from sampler import compute_jp_certificate, run_jp_imla_chain, soft_threshold


def test_phantoms() -> None:
    for name in ("geometric", "shepp_logan", "cameraman"):
        p = get_phantom(name, 256)
        assert p.shape == (256, 256)
        assert p.dtype == np.float64
        assert np.all(np.isfinite(p))
        assert 0.0 <= p.min() and p.max() <= 1.0


def test_operators() -> None:
    ops = DeconvOperators.build(256, 2.0, 0.05, 1e-3, 0.3, device="cpu", dtype=torch.float64)
    kappa_f = float(ops.H_hat.max() / ops.H_hat.min())
    assert abs(kappa_f - 4e5) / 4e5 < 1e-4

    x = torch.randn(256, 256, dtype=torch.float64)
    q = torch.randn(2, 256, 256, dtype=torch.float64)
    lhs = float(torch.sum(ops.grad_D(x) * q))
    rhs = float(torch.sum(x * ops.div_DT(q)))
    assert abs(lhs - rhs) < 1e-10

    dtd_spatial = ops.div_DT(ops.grad_D(x))
    dtd_fft = torch.fft.irfft2(ops.dtd_hat * torch.fft.rfft2(x), s=(256, 256))
    assert float(torch.max(torch.abs(dtd_spatial - dtd_fft))) < 1e-11


def test_jp_certificate_decreases() -> None:
    ops = DeconvOperators.build(64, 2.0, 0.05, 1e-3, 0.3, device="cpu", dtype=torch.float64)
    x_star = get_phantom("geometric", 64)
    _, y, h_data_hat = ops.make_observation(x_star, 42)
    tau = 0.5 * 0.141
    rho_a = 3.0
    inv_denom = 1.0 / ((1.0 + 1.0 / tau) * ops.H_hat + rho_a * ops.dtd_hat)
    rhs_base = h_data_hat + (1.0 / tau) * ops.M_hat * torch.fft.rfft2(y)

    z = torch.zeros((2, 64, 64), dtype=torch.float64)
    u = torch.zeros((2, 64, 64), dtype=torch.float64)
    certs = []
    for k in range(1, 51):
        rhs = rhs_base + rho_a * torch.fft.rfft2(ops.div_DT(z - u))
        x = torch.fft.irfft2(inv_denom * rhs, s=(64, 64))
        dx = ops.grad_D(x)
        z = soft_threshold(dx + u, ops.rho_tv / rho_a)
        u = u + (dx - z)
        if k in (12, 50):
            certs.append(compute_jp_certificate(ops, x, z, u, y, h_data_hat, tau, rho_a)["U_k"])
    assert certs[1] < certs[0] * 0.1


def test_jp_short_chain() -> None:
    ops = DeconvOperators.build(64, 2.0, 0.05, 1e-3, 0.3, device="cpu", dtype=torch.float64)
    x_star = get_phantom("geometric", 64)
    x_gt, y, h_data_hat = ops.make_observation(x_star, 42)
    out = run_jp_imla_chain(ops, x_gt, y, h_data_hat, n_iters=20, seed=1, checkpoints=(10, 20))
    assert out["ckpt_sse"][20] < out["ckpt_sse"][10]


def test_metrics() -> None:
    rng = np.random.default_rng(7)
    chains = rng.normal(0.0, 1.0, size=(4, 1000))
    res = rank_normalized_split_rhat_and_ess(chains)
    assert res["split_rhat"] < 1.03
    assert res["bulk_ess"] > 3000

    # Spread & pixel R-hat check
    sums = [np.sum(rng.normal(2.0, 3.0, size=(1000, 8, 8)), axis=0) for _ in range(4)]
    sum_sqs = [
        np.sum(rng.normal(2.0, 3.0, size=(1000, 8, 8)) ** 2, axis=0) for _ in range(4)
    ]
    # Use consistent samples for exact check
    samples = rng.normal(2.0, 3.0, size=(4, 2000, 8, 8))
    sums = [np.sum(samples[i], axis=0) for i in range(4)]
    sum_sqs = [np.sum(samples[i] ** 2, axis=0) for i in range(4)]
    sp = compute_posterior_spread(sums, sum_sqs, 2000)
    assert abs(sp["mean_std"] - 3.0) < 0.1
    rh = classical_per_pixel_rhat(sums, sum_sqs, 2000)
    assert rh["max_rhat"] < 1.02

    x_star = np.zeros((8, 8))
    x_star[0, 0] = 1.0
    sse_res = summarize_per_chain_sse([x_star + 1.0, x_star + 1.0], x_star)
    assert math.isclose(sse_res["sse_mean"], 64.0)
    assert math.isclose(compute_psnr(x_star + 1.0, x_star), 0.0)


def test_general_preconditioner_m_neq_h() -> None:
    ops = DeconvOperators.build(
        32, 2.0, 0.05, 1e-3, 0.3, device="cpu", dtype=torch.float64,
        preconditioner="damped", eta_M=1e-2,
    )
    assert ops.m_M < 0.2 and abs(ops.L_M - 1.0) < 1e-3
    x_star = get_phantom("geometric", 32)
    x_gt, y, h_data_hat = ops.make_observation(x_star, 7)
    out = run_jp_imla_chain(ops, x_gt, y, h_data_hat, n_iters=20, seed=1, checkpoints=(10, 20))
    assert out["ckpt_sse"][20] < out["ckpt_sse"][10]


if __name__ == "__main__":
    test_phantoms()
    test_operators()
    test_jp_certificate_decreases()
    test_jp_short_chain()
    test_general_preconditioner_m_neq_h()
    test_metrics()
    print("All unit tests passed!")
