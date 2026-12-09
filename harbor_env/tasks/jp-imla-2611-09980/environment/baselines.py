"""Baseline samplers: SP-MYULA (preconditioned Euler on U_lam) and MYULA (Euclidean Euler)."""

import math
import time
import torch

from operators import DeconvOperators

BASE_CHECKPOINTS = (10, 50, 200, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000)


def soft_threshold(v: torch.Tensor, thresh: float) -> torch.Tensor:
    return torch.sign(v) * torch.clamp(torch.abs(v) - thresh, min=0.0)


def _build_scalar_helpers(n: int, dev: torch.device):
    ky_idx = torch.fft.fftfreq(n, device=dev, dtype=torch.float64) * n
    kx_idx = torch.fft.rfftfreq(n, device=dev, dtype=torch.float64) * n
    k_rad = torch.sqrt(ky_idx[:, None] ** 2 + kx_idx[None, :] ** 2)
    hf_mask = k_rad > (n / 4.0)
    rfft_weights = torch.full((1, n // 2 + 1), 2.0, device=dev, dtype=torch.float64)
    rfft_weights[0, 0] = 1.0
    if n % 2 == 0:
        rfft_weights[0, -1] = 1.0
    return hf_mask, rfft_weights, float(n * n)


def _record_scalars(
    ops: DeconvOperators,
    X: torch.Tensor,
    y: torch.Tensor,
    hf_mask: torch.Tensor,
    rfft_weights: torch.Tensor,
    d_float: float,
    scalars: dict[str, list[float]],
) -> None:
    x64 = X.to(torch.float64)
    tv_v = ops.tv_val(X)
    f_v = ops.f_val(X, y)
    x_hat_full = torch.fft.rfft2(x64)
    hf_v = float(
        torch.sum((x_hat_full.real ** 2 + x_hat_full.imag ** 2) * rfft_weights * hf_mask)
        / (d_float * d_float)
    )
    scalars["energy"].append(f_v + tv_v)
    scalars["tv"].append(tv_v)
    scalars["hf_energy"].append(hf_v)
    scalars["spatial_mean"].append(float(torch.mean(x64)))


def run_sp_myula_chain(
    ops: DeconvOperators,
    x_gt: torch.Tensor,
    y: torch.Tensor,
    h_data_hat: torch.Tensor,
    n_iters: int = 200_000,
    delta: float = 9.45e-3,
    lam: float = 5e-3,
    k_admm: int = 50,
    rho_a: float = 10.0,
    seed: int = 0,
    checkpoints: tuple[int, ...] = BASE_CHECKPOINTS,
    scalar_stride: int = 100,
    use_cudagraph: bool = True,
) -> dict[str, object]:
    """Run one cold-start (X_0 = 0) chain of SP-MYULA (Appendix C Eq. 45).

    Update:
      X_{n+1} = X_n - delta * [ M^{-1}(H X_n - h_data) + (1/lam)*(X_n - prox^M_{lam g}(X_n)) ]
                + sqrt(2*delta) * M^{-1/2} xi_n
    Since M = H, M^{-1}(H X_n - h_data) = X_n - H^{-1} h_data.
    """
    dev = ops.device
    dt = ops.dtype
    n = ops.size
    inv_lam = 1.0 / lam
    sqrt_2delta = math.sqrt(2.0 * delta)
    thresh = ops.rho_tv / rho_a

    x_ml = torch.fft.irfft2(h_data_hat / ops.H_hat, s=(n, n))
    inv_lam_M_hat = inv_lam * ops.M_hat
    inv_denom = 1.0 / (inv_lam_M_hat + rho_a * ops.dtd_hat)
    hf_mask, rfft_weights, d_float = _build_scalar_helpers(n, dev)

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    X = torch.zeros((n, n), device=dev, dtype=dt)
    u_admm = torch.zeros((n, n), device=dev, dtype=dt)
    z_admm = torch.zeros((2, n, n), device=dev, dtype=dt)
    nu_admm = torch.zeros((2, n, n), device=dev, dtype=dt)
    xi = torch.zeros((n, n), device=dev, dtype=dt)

    sum_x = torch.zeros((n, n), device=dev, dtype=torch.float64)
    sum_x2 = torch.zeros((n, n), device=dev, dtype=torch.float64)

    def one_step() -> None:
        rhs_base_hat = inv_lam_M_hat * torch.fft.rfft2(X)
        u_cur = u_admm
        z_cur = z_admm
        nu_cur = nu_admm
        for _ in range(k_admm):
            rhs_hat = rhs_base_hat + rho_a * torch.fft.rfft2(ops.div_DT(z_cur - nu_cur))
            u_cur = torch.fft.irfft2(inv_denom * rhs_hat, s=(n, n))
            du = ops.grad_D(u_cur)
            z_cur = soft_threshold(du + nu_cur, thresh)
            nu_cur = nu_cur + (du - z_cur)
        noise = sqrt_2delta * torch.fft.irfft2(ops.M_inv_sqrt_hat * torch.fft.rfft2(xi), s=(n, n))
        X.copy_(X - delta * ((X - x_ml) + inv_lam * (X - u_cur)) + noise)
        u_admm.copy_(u_cur)
        z_admm.copy_(z_cur)
        nu_admm.copy_(nu_cur)
        x64 = X.to(torch.float64)
        sum_x.add_(x64)
        sum_x2.add_(x64 * x64)

    cg = None
    if use_cudagraph and dev.type == "cuda":
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(device=dev))
        with torch.cuda.stream(s):
            for _ in range(3):
                one_step()
        torch.cuda.current_stream(device=dev).wait_stream(s)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            one_step()
        # Reset buffers after warmup capture
        X.zero_()
        u_admm.zero_()
        z_admm.zero_()
        nu_admm.zero_()
        sum_x.zero_()
        sum_x2.zero_()

    ckpt_set = set(checkpoints)
    ckpt_sse: dict[int, float] = {}
    scalars: dict[str, list[float]] = {
        "energy": [],
        "tv": [],
        "hf_energy": [],
        "spatial_mean": [],
    }
    x_gt64 = x_gt.to(torch.float64)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    for it in range(1, n_iters + 1):
        xi.normal_(generator=gen)
        if cg is not None:
            cg.replay()
        else:
            one_step()

        if it in ckpt_set:
            mean_now = sum_x / float(it)
            diff = mean_now - x_gt64
            ckpt_sse[it] = float(torch.sum(diff * diff))

        if it % scalar_stride == 0:
            _record_scalars(ops, X, y, hf_mask, rfft_weights, d_float, scalars)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = time.perf_counter() - t0

    return {
        "method": "SP-MYULA",
        "seed": seed,
        "n_iters": n_iters,
        "elapsed_sec": elapsed,
        "sum_x": sum_x.cpu().numpy(),
        "sum_x2": sum_x2.cpu().numpy(),
        "ckpt_sse": ckpt_sse,
        "scalars": scalars,
    }


def run_myula_chain(
    ops: DeconvOperators,
    x_gt: torch.Tensor,
    y: torch.Tensor,
    h_data_hat: torch.Tensor,
    n_iters: int = 200_000,
    delta: float = 3e-3,
    lam: float = 5e-3,
    k_prox: int = 15,
    rho_a: float = 200.0,
    seed: int = 0,
    checkpoints: tuple[int, ...] = BASE_CHECKPOINTS,
    scalar_stride: int = 100,
    use_cudagraph: bool = True,
) -> dict[str, object]:
    """Run one cold-start (X_0 = 0) chain of unpreconditioned MYULA (Durmus et al., 2018)."""
    dev = ops.device
    dt = ops.dtype
    n = ops.size
    inv_lam = 1.0 / lam
    sqrt_2delta = math.sqrt(2.0 * delta)
    alpha = lam * ops.rho_tv
    tau_chambolle = 0.12

    h_data = torch.fft.irfft2(h_data_hat, s=(n, n))
    hf_mask, rfft_weights, d_float = _build_scalar_helpers(n, dev)

    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)

    X = torch.zeros((n, n), device=dev, dtype=dt)
    p_dual = torch.zeros((2, n, n), device=dev, dtype=dt)
    xi = torch.zeros((n, n), device=dev, dtype=dt)

    sum_x = torch.zeros((n, n), device=dev, dtype=torch.float64)
    sum_x2 = torch.zeros((n, n), device=dev, dtype=torch.float64)

    def one_step() -> None:
        x_over_alpha = X / alpha
        p_cur = p_dual
        for _ in range(k_prox):
            grad_p = ops.grad_D(ops.div_DT(p_cur) - x_over_alpha)
            p_cur = torch.clamp(p_cur - tau_chambolle * grad_p, -1.0, 1.0)
        u_prox = X - alpha * ops.div_DT(p_cur)
        grad_f = ops.apply_H(X) - h_data
        drift = grad_f + inv_lam * (X - u_prox)
        X.copy_(X - delta * drift + sqrt_2delta * xi)
        p_dual.copy_(p_cur)
        x64 = X.to(torch.float64)
        sum_x.add_(x64)
        sum_x2.add_(x64 * x64)

    cg = None
    if use_cudagraph and dev.type == "cuda":
        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(device=dev))
        with torch.cuda.stream(s):
            for _ in range(3):
                one_step()
        torch.cuda.current_stream(device=dev).wait_stream(s)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            one_step()
        X.zero_()
        p_dual.zero_()
        sum_x.zero_()
        sum_x2.zero_()

    ckpt_set = set(checkpoints)
    ckpt_sse: dict[int, float] = {}
    scalars: dict[str, list[float]] = {
        "energy": [],
        "tv": [],
        "hf_energy": [],
        "spatial_mean": [],
    }
    x_gt64 = x_gt.to(torch.float64)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    t0 = time.perf_counter()

    for it in range(1, n_iters + 1):
        xi.normal_(generator=gen)
        if cg is not None:
            cg.replay()
        else:
            one_step()

        if it in ckpt_set:
            mean_now = sum_x / float(it)
            diff = mean_now - x_gt64
            ckpt_sse[it] = float(torch.sum(diff * diff))

        if it % scalar_stride == 0:
            _record_scalars(ops, X, y, hf_mask, rfft_weights, d_float, scalars)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed = time.perf_counter() - t0

    return {
        "method": "MYULA",
        "seed": seed,
        "n_iters": n_iters,
        "elapsed_sec": elapsed,
        "sum_x": sum_x.cpu().numpy(),
        "sum_x2": sum_x2.cpu().numpy(),
        "ckpt_sse": ckpt_sse,
        "scalars": scalars,
    }
