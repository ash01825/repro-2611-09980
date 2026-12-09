"""Build the 10-task Harbor RL dataset (6 train + 4 held-out eval) for arXiv:2611.09980v1."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
HARBOR_ROOT = Path(__file__).resolve().parent
TASKS_DIR = HARBOR_ROOT / "tasks"

# Ensure repo root is importable for reference precomputation
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from operators import DeconvOperators


# ---------------------------------------------------------------------------
# Procedural phantom generators (embedded into tests/verify.py, NEVER /app)
# ---------------------------------------------------------------------------

PHANTOM_CODE = '''
def make_procedural_phantom(size: int, seed: int) -> np.ndarray:
    """Generate deterministic piecewise-constant + smooth test phantom purely inside verifier."""
    rng = np.random.default_rng(seed)
    img = np.zeros((size, size), dtype=np.float64)
    yy, xx = np.ogrid[:size, :size]
    yn = yy / float(size)
    xn = xx / float(size)

    # Background smooth gradient or base ellipse
    cx0 = float(rng.uniform(0.42, 0.58))
    cy0 = float(rng.uniform(0.42, 0.58))
    rx0 = float(rng.uniform(0.24, 0.34))
    ry0 = float(rng.uniform(0.20, 0.32))
    theta0 = float(rng.uniform(0.0, math.pi))
    ct, st = math.cos(theta0), math.sin(theta0)
    xr = ct * (xn - cx0) + st * (yn - cy0)
    yr = -st * (xn - cx0) + ct * (yn - cy0)
    img[(xr / rx0) ** 2 + (yr / ry0) ** 2 <= 1.0] = float(rng.uniform(0.75, 1.0))

    # 2 to 3 rectangles
    n_rect = int(rng.integers(2, 4))
    for _ in range(n_rect):
        y0 = int(round(float(rng.uniform(0.15, 0.60)) * size))
        y1 = int(round(min(0.88, y0 / float(size) + float(rng.uniform(0.10, 0.25))) * size))
        x0 = int(round(float(rng.uniform(0.15, 0.60)) * size))
        x1 = int(round(min(0.88, x0 / float(size) + float(rng.uniform(0.10, 0.25))) * size))
        if y1 > y0 and x1 > x0:
            img[y0:y1, x0:x1] = float(rng.uniform(0.35, 0.90))

    # 2 to 4 disks
    n_disks = int(rng.integers(2, 5))
    for _ in range(n_disks):
        cx = float(rng.uniform(0.22, 0.78))
        cy = float(rng.uniform(0.22, 0.78))
        rad = float(rng.uniform(0.05, 0.13))
        val = float(rng.uniform(0.20, 1.00))
        img[(yn - cy) ** 2 + (xn - cx) ** 2 <= rad ** 2] = val

    return np.clip(img, 0.0, 1.0)
'''

exec(compile(PHANTOM_CODE, "<phantom_code>", "exec"), globals())


# ---------------------------------------------------------------------------
# Oracle implementations (shipped to solution/sampler.py)
# ---------------------------------------------------------------------------

ORACLE_GAUSS_PIMLA = '''"""Oracle P-IMLA sampler for smooth Gaussian targets (Eq. 9 & Theorem 2)."""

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
        w = X + sqrt_tau * torch.fft.irfft2(ops.M_inv_sqrt_hat * torch.fft.rfft2(xi), s=(n, n))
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
'''


ORACLE_TV_PROX_ADMM = '''"""Oracle Fourier-ADMM solver for prox^M_{tau(f+g)} and Prop. 16 primal-dual certificate U_K."""

import math
import torch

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
    """Primal-dual inner-error certificate U_K from Appendix B.1 Prop. 16 Eq. (41)-(42)."""
    y_k = torch.clamp(rho_a * u_k, -ops.rho_tv, ops.rho_tv)
    dx_k = ops.grad_D(x_k)
    h_data = torch.fft.irfft2(h_data_hat, s=(ops.size, ops.size))
    grad_F = ops.apply_H(x_k) - h_data + (1.0 / tau) * ops.apply_M(x_k - w)
    a_k = grad_F + ops.div_DT(y_k)
    c_k = float(ops.rho_tv * torch.sum(torch.abs(dx_k)) - torch.sum(y_k * dx_k))
    mu_prox = ops.m_M + 1.0 / tau
    a_norm_sq = ops.m_inv_norm_sq(a_k)
    U_k = max(0.0, c_k + a_norm_sq / (2.0 * mu_prox))
    prox_err_bound = math.sqrt(2.0 * U_k / mu_prox)
    reflected_err_bound = 2.0 * prox_err_bound
    return {
        "U_k": float(U_k),
        "c_k": float(c_k),
        "a_norm_sq": float(a_norm_sq),
        "prox_err_bound_M": float(prox_err_bound),
        "reflected_err_bound_M": float(reflected_err_bound),
    }


def solve_tv_prox(
    ops: DeconvOperators,
    w: torch.Tensor,
    h_data_hat: torch.Tensor,
    tau: float,
    k_admm: int = 50,
    rho_a: float = 3.0,
) -> dict[str, object]:
    """Solve prox^M_{tau(f+g)}(w) via 2-block Fourier-ADMM and return Prop. 16 certificate."""
    dev = ops.device
    dt = ops.dtype
    n = ops.size
    thresh = ops.rho_tv / rho_a
    inv_denom = 1.0 / (ops.H_hat + (1.0 / tau) * ops.M_hat + rho_a * ops.dtd_hat)
    rhs_base_hat = h_data_hat + (1.0 / tau) * ops.M_hat * torch.fft.rfft2(w)

    x_k = w.clone()
    z_k = torch.zeros((2, n, n), device=dev, dtype=dt)
    u_k = torch.zeros((2, n, n), device=dev, dtype=dt)

    for _ in range(k_admm):
        rhs_hat = rhs_base_hat + rho_a * torch.fft.rfft2(ops.div_DT(z_k - u_k))
        x_k = torch.fft.irfft2(inv_denom * rhs_hat, s=(n, n))
        dx_k = ops.grad_D(x_k)
        z_k = soft_threshold(dx_k + u_k, thresh)
        u_k = u_k + (dx_k - z_k)

    cert = compute_jp_certificate(ops, x_k, z_k, u_k, w, h_data_hat, tau, rho_a)
    return {
        "x": x_k,
        "z": z_k,
        "u": u_k,
        **cert,
    }
'''


ORACLE_JP_IMLA_CPU = '''"""Oracle batched JP-IMLA sampler for CPU TV deconvolution (Section 3 & Appendix B)."""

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
    lam_ref = 5e-3
    if ops.rho_tv == 0.0:
        delta = 2.0 / math.sqrt(m_M * L_M)
    else:
        delta = 2.0 / math.sqrt(m_M * (L_M + 1.0 / lam_ref))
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
        k_admm = 30
        rho_a = 5.0 * ops.rho_tv
        thresh = ops.rho_tv / rho_a
        inv_denom = 1.0 / (ops.H_hat + (1.0 / tau) * ops.M_hat + rho_a * ops.dtd_hat)
        inv_tau_M_hat = (1.0 / tau) * ops.M_hat
        z_admm = torch.zeros((n_chains, 2, n, n), device=dev, dtype=dt)
        u_admm = torch.zeros((n_chains, 2, n, n), device=dev, dtype=dt)

        for it in range(1, n_iters + 1):
            xi = torch.stack(
                [torch.randn((n, n), generator=g, device=dev, dtype=dt) for g in gens],
                dim=0,
            )
            w = X + sqrt_tau * torch.fft.irfft2(ops.M_inv_sqrt_hat * torch.fft.rfft2(xi), s=(n, n))
            rhs_base_hat = h_data_hat[None] + inv_tau_M_hat * torch.fft.rfft2(w)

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

    samples = np.stack(draws, axis=1).astype(np.float64)
    return {
        "sum_x": sum_x.cpu().numpy().astype(np.float64),
        "sum_x2": sum_x2.cpu().numpy().astype(np.float64),
        "samples": samples,
        "n_iters": int(n_iters),
    }
'''


ORACLE_PICARD_MOREAU = '''"""Oracle Algorithm 1 Picard P-IMLA_lambda sampler with M-Moreau envelope."""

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
'''


ORACLE_JP_IMLA_GPU = '''"""Oracle JP-IMLA sampler for 256x256 TV deconvolution (Section 3 & Appendix B)."""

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
'''


# ---------------------------------------------------------------------------
# Reference precomputation helpers for CPU TV tasks
# ---------------------------------------------------------------------------

def _precompute_tv_ref(ops: DeconvOperators, y: torch.Tensor, h_data_hat: torch.Tensor, n_chains: int = 16, n_iters: int = 500) -> tuple[np.ndarray, np.ndarray]:
    ns = {}
    exec(compile(ORACLE_JP_IMLA_CPU, "<oracle_jp>", "exec"), ns)
    # Use higher ADMM steps (k_admm=50) for high-precision verifier reference
    src = ORACLE_JP_IMLA_CPU.replace("k_admm = 30", "k_admm = 50")
    ns = {}
    exec(compile(src, "<oracle_jp_ref>", "exec"), ns)
    seeds = [10000 + i for i in range(n_chains)]
    out = ns["sample_chains"](ops, y, h_data_hat, n_chains=n_chains, n_iters=n_iters, seeds=seeds)
    total_n = float(n_chains * n_iters)
    ex = np.sum(out["sum_x"], axis=0) / total_n
    ex2 = np.sum(out["sum_x2"], axis=0) / total_n
    sig = np.sqrt(np.maximum(0.0, ex2 - ex * ex))
    return ex.astype(np.float64), sig.astype(np.float64)


def _precompute_picard_ref(ops: DeconvOperators, y: torch.Tensor, h_data_hat: torch.Tensor, lam: float, n_chains: int = 12, n_iters: int = 400) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ns = {}
    exec(compile(ORACLE_PICARD_MOREAU, "<oracle_picard_ref>", "exec"), ns)
    seeds = [20000 + i for i in range(n_chains)]
    out = ns["sample_chains"](ops, y, h_data_hat, n_chains=n_chains, n_iters=n_iters, seeds=seeds, lam=lam)
    total_n = float(n_chains * n_iters)
    ex = np.sum(out["sum_x"], axis=0) / total_n
    ex2 = np.sum(out["sum_x2"], axis=0) / total_n
    sig = np.sqrt(np.maximum(0.0, ex2 - ex * ex))
    samps = out["samples"].reshape(-1, ops.size, ops.size)
    draw_mean = np.mean(samps, axis=0)
    s_hat = np.fft.rfft2(samps - draw_mean[None, :, :])
    spec_ref = np.mean(s_hat.real ** 2 + s_hat.imag ** 2, axis=0) / float(ops.size * ops.size)
    return ex.astype(np.float64), sig.astype(np.float64), spec_ref.astype(np.float64)


# ---------------------------------------------------------------------------
# Common file templates
# ---------------------------------------------------------------------------

TEST_SH = """#!/bin/bash
set -u

mkdir -p /logs/verifier
echo "0.0" > /logs/verifier/reward.txt

if ! python3 /tests/verify.py; then
    echo "0.0" > /logs/verifier/reward.txt
    exit 0
fi
"""

SOLVE_SH = """#!/bin/bash
set -euo pipefail

cp /solution/sampler.py /app/sampler.py
"""

DOCKERFILE_CPU = """FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \\
    PYTHONUNBUFFERED=1 \\
    PYTHONPATH=/app

RUN pip install --no-cache-dir \\
    scipy==1.15.2

WORKDIR /app

COPY operators.py /app/operators.py
COPY metrics.py /app/metrics.py
COPY sampler.py /app/sampler.py
"""

DOCKERFILE_GPU = """FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \\
    PYTHONUNBUFFERED=1 \\
    PYTHONPATH=/app

RUN pip install --no-cache-dir \\
    scipy==1.15.2 \\
    scikit-image==0.25.2

WORKDIR /app

COPY operators.py /app/operators.py
COPY metrics.py /app/metrics.py
COPY sampler.py /app/sampler.py
"""


def make_task_toml(
    name: str,
    description: str,
    keywords: list[str],
    difficulty: str,
    is_gpu: bool = False,
) -> str:
    env_block = (
        'build_timeout_sec = 600.0\ncpus = 4\nmemory_mb = 8192\ngpus = 1\ngpu_types = ["L4"]\nworkdir = "/app"'
        if is_gpu
        else 'build_timeout_sec = 600.0\ncpus = 2\nmemory_mb = 4096\nworkdir = "/app"'
    )
    agent_to = 600.0 if is_gpu else 300.0
    ver_to = 300.0 if is_gpu else 180.0
    kw_str = ", ".join(json.dumps(k) for k in keywords)
    desc_str = json.dumps(description)
    return f"""schema_version = "1.4"
artifacts = ["/app/sampler.py"]

[task]
name = {json.dumps(name)}
version = "1.0.0"
description = {desc_str}
keywords = [{kw_str}]

[metadata]
author_name = "Ashutosh"
difficulty = "{difficulty}"
category = "scientific-computing"

[agent]
timeout_sec = {agent_to}

[verifier]
timeout_sec = {ver_to}
environment_mode = "separate"

[environment]
{env_block}
"""


STUB_SAMPLER_STD = '''"""Stub sampler for preconditioned Langevin MCMC."""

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
'''

STUB_SAMPLER_PICARD = '''"""Stub sampler for Algorithm 1 Picard P-IMLA_lambda with M-Moreau envelope."""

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
'''

STUB_SAMPLER_PROX = '''"""Stub Fourier-ADMM proximal solver and Prop. 16 primal-dual certificate."""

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
'''


# ---------------------------------------------------------------------------
# Verifier generators
# ---------------------------------------------------------------------------

VERIFY_COMMON_HEAD = '''"""Hardened anti-reward-hacking verifier."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import sys
import traceback

import numpy as np
import torch

_APP_DIR = os.environ.get("HARBOR_APP_DIR", "/app")
if _APP_DIR not in sys.path:
    sys.path.insert(0, _APP_DIR)

from metrics import (
    classical_per_pixel_rhat,
    compute_posterior_spread,
)
from operators import DeconvOperators

REWARD_PATH = Path(os.environ.get("HARBOR_REWARD_PATH", "/logs/verifier/reward.txt"))
'''

VERIFY_HELPERS = '''
def _to_numpy(arr: object) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().to(torch.float64).numpy()
    return np.asarray(arr, dtype=np.float64)


def _write_reward(val: float) -> None:
    REWARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    REWARD_PATH.write_text(f"{val:.6f}\\n", encoding="utf-8")


def _tv_l1_np(x: np.ndarray) -> float:
    dx = np.roll(x, -1, axis=-1) - x
    dy = np.roll(x, -1, axis=-2) - x
    return float(np.sum(np.abs(dx)) + np.sum(np.abs(dy)))


def _check_contract_and_samples(
    out: object, n_chains: int, n_iters: int, size: int, tag: str
) -> tuple[list[str], np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    failures: list[str] = []
    if not isinstance(out, dict):
        return [f"{tag}: return value must be a dict"], None, None, None
    for key in ("sum_x", "sum_x2", "samples", "n_iters"):
        if key not in out:
            return [f"{tag}: missing required key {key!r}"], None, None, None
    if int(out["n_iters"]) != n_iters:
        failures.append(f"{tag}: n_iters mismatch ({out['n_iters']} != {n_iters})")

    sum_x = _to_numpy(out["sum_x"])
    sum_x2 = _to_numpy(out["sum_x2"])
    samples = _to_numpy(out["samples"])
    if sum_x.shape != (n_chains, size, size) or sum_x2.shape != (n_chains, size, size):
        failures.append(f"{tag}: shape mismatch sum_x={sum_x.shape}, sum_x2={sum_x2.shape}")
        return failures, None, None, None
    if samples.shape != (n_chains, 16, size, size):
        failures.append(f"{tag}: samples shape {samples.shape} != {(n_chains, 16, size, size)}")
        return failures, None, None, None
    if not (np.all(np.isfinite(sum_x)) and np.all(np.isfinite(sum_x2)) and np.all(np.isfinite(samples))):
        failures.append(f"{tag}: non-finite values in outputs")
        return failures, None, None, None

    # Check draw distinctness within & across chains
    if n_chains >= 2:
        inter_chain_diff = float(np.mean(np.abs(sum_x[0] - sum_x[1]))) / float(n_iters)
        if inter_chain_diff < 1e-6:
            failures.append(f"{tag}: chains 0 and 1 are identical (diff={inter_chain_diff:.2e})")
        draw_chain_diff = float(np.mean(np.abs(samples[0] - samples[1])))
        if draw_chain_diff < 1e-6:
            failures.append(f"{tag}: samples across chains are identical")

    draw_step_diff = float(np.mean(np.abs(samples[:, 1:] - samples[:, :-1])))
    if draw_step_diff < 1e-6:
        failures.append(f"{tag}: consecutive draws in samples are identical")

    # Draw-moment consistency with sum_x / sum_x2
    all_mean = np.mean(sum_x, axis=0) / float(n_iters)
    ex = np.sum(sum_x, axis=0) / float(n_chains * n_iters)
    ex2 = np.sum(sum_x2, axis=0) / float(n_chains * n_iters)
    all_std_map = np.sqrt(np.maximum(0.0, ex2 - ex * ex))
    all_mean_std = float(np.mean(all_std_map))

    pooled_draws = samples.reshape(-1, size, size)
    draw_mean = np.mean(pooled_draws, axis=0)
    draw_std_map = np.std(pooled_draws, axis=0, ddof=1)
    draw_mean_std = float(np.mean(draw_std_map))

    rmse_mean_diff = float(np.sqrt(np.mean((draw_mean - all_mean) ** 2)))
    if rmse_mean_diff > max(0.45 * max(all_mean_std, 1e-6), 0.15):
        failures.append(
            f"{tag}: draw mean inconsistent with sum_x/n_iters (rmse={rmse_mean_diff:.4f}, all_std={all_mean_std:.4f})"
        )
    if all_mean_std > 1e-8:
        std_ratio = draw_mean_std / all_mean_std
        if std_ratio < 0.55 or std_ratio > 1.55:
            failures.append(
                f"{tag}: draw std {draw_mean_std:.4f} inconsistent with moment std {all_mean_std:.4f} (ratio={std_ratio:.3f})"
            )

    # Individual draws must be rougher than posterior mean
    mean_draw_tv = float(np.mean([_tv_l1_np(pooled_draws[i]) for i in range(pooled_draws.shape[0])]))
    mean_img_tv = _tv_l1_np(draw_mean)
    if mean_img_tv > 1e-8 and mean_draw_tv < 1.10 * mean_img_tv:
        failures.append(
            f"{tag}: draws lack stochastic roughness (draw_tv={mean_draw_tv:.2f} vs mean_tv={mean_img_tv:.2f})"
        )

    return failures, sum_x, sum_x2, samples


def _spectral_band_ratios(samples: np.ndarray, ops: DeconvOperators, subtract_mean: np.ndarray | None = None) -> dict[str, float]:
    n = ops.size
    d = float(n * n)
    flat = samples.reshape(-1, n, n)
    if subtract_mean is not None:
        flat = flat - subtract_mean[None, :, :]
    s_hat = np.fft.rfft2(flat)
    emp_pow = np.mean(s_hat.real ** 2 + s_hat.imag ** 2, axis=0) / d
    tgt_pow = 1.0 / ops.H_hat.detach().cpu().numpy()

    ky = np.fft.fftfreq(n) * n
    kx = np.fft.rfftfreq(n) * n
    krad = np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
    bands = {
        "low": (krad > 0.0) & (krad <= n / 8.0),
        "mid": (krad > n / 8.0) & (krad <= n / 4.0),
        "high": krad > n / 4.0,
    }
    return {
        b: float(np.mean(emp_pow[mask]) / np.mean(tgt_pow[mask]))
        for b, mask in bands.items()
    }


def _check_determinism_and_seed_sensitivity(sampler_mod, ops: DeconvOperators, y: torch.Tensor, hd: torch.Tensor, extra_kwargs: dict | None = None) -> list[str]:
    kw = dict(extra_kwargs or {})
    n_det_iters = 32
    out_a = sampler_mod.sample_chains(ops=ops, y=y.clone(), h_data_hat=hd.clone(), n_chains=2, n_iters=n_det_iters, seeds=[101, 102], **kw)
    out_b = sampler_mod.sample_chains(ops=ops, y=y.clone(), h_data_hat=hd.clone(), n_chains=2, n_iters=n_det_iters, seeds=[101, 102], **kw)
    out_c = sampler_mod.sample_chains(ops=ops, y=y.clone(), h_data_hat=hd.clone(), n_chains=2, n_iters=n_det_iters, seeds=[201, 202], **kw)

    failures: list[str] = []
    for name, o in (("det_a", out_a), ("det_b", out_b), ("diff_seed", out_c)):
        if not isinstance(o, dict) or "sum_x" not in o or "samples" not in o:
            return [f"determinism_probe({name}): invalid return dict"]
    sa, sb, sc = _to_numpy(out_a["sum_x"]), _to_numpy(out_b["sum_x"]), _to_numpy(out_c["sum_x"])
    da, db, dc = _to_numpy(out_a["samples"]), _to_numpy(out_b["samples"]), _to_numpy(out_c["samples"])
    if not (np.all(np.isfinite(sa)) and np.all(np.isfinite(sb)) and np.all(np.isfinite(sc))):
        return ["determinism_probe: non-finite values"]
    if float(np.max(np.abs(sa - sb))) > 1e-9 or float(np.max(np.abs(da - db))) > 1e-9:
        failures.append("determinism_gate: identical seeds did not produce identical outputs")
    if float(np.mean(np.abs(sa - sc))) / float(n_det_iters) < 1e-6 or float(np.mean(np.abs(da - dc))) < 1e-6:
        failures.append("seed_sensitivity_gate: different seeds produced identical outputs")
    return failures
'''


def build_gauss_verifier(
    task_id: str,
    size: int,
    sigma_blur: float,
    sigma_noise: float,
    eta_ridge: float,
    preconditioner: str,
    eta_M: float | None,
    use_override_M: bool,
    phantom_seed: int,
    obs_seed: int,
    n_chains: int,
    n_iters: int,
    rel_err_good: float,
    rel_err_bad: float,
) -> str:
    override_block = ""
    if use_override_M:
        override_block = f"""
    ky = torch.fft.fftfreq(size, device=dev, dtype=dtype) * size
    kx = torch.fft.rfftfreq(size, device=dev, dtype=dtype) * size
    mod = 0.85 + 0.35 * (torch.sin(math.pi * kx / size)[None, :] ** 2) * (torch.cos(math.pi * ky / size)[:, None] ** 2)
    base_ops = DeconvOperators.build(size=size, sigma_blur={sigma_blur}, sigma_noise={sigma_noise}, eta_ridge={eta_ridge}, rho_tv=0.0, device=dev, dtype=dtype)
    m_override = mod * ((base_ops.A_hat ** 2) / ({sigma_noise} ** 2) + 0.01)
    ops = DeconvOperators.build(size=size, sigma_blur={sigma_blur}, sigma_noise={sigma_noise}, eta_ridge={eta_ridge}, rho_tv=0.0, device=dev, dtype=dtype, M_hat_override=m_override)
"""
    else:
        eta_m_repr = repr(eta_M)
        override_block = f"""
    ops = DeconvOperators.build(size=size, sigma_blur={sigma_blur}, sigma_noise={sigma_noise}, eta_ridge={eta_ridge}, rho_tv=0.0, device=dev, dtype=dtype, preconditioner={preconditioner!r}, eta_M={eta_m_repr})
"""

    return (
        VERIFY_COMMON_HEAD
        + PHANTOM_CODE
        + VERIFY_HELPERS
        + f"""
TASK_ID = {task_id!r}
SIZE = {size}
PHANTOM_SEED = {phantom_seed}
OBS_SEED = {obs_seed}
N_CHAINS = {n_chains}
N_ITERS = {n_iters}
SEEDS = [101, 102, 103, 104]
REL_ERR_GOOD = {rel_err_good}
REL_ERR_BAD = {rel_err_bad}


def evaluate() -> tuple[float, dict[str, object]]:
    import sampler

    if not hasattr(sampler, "sample_chains"):
        return 0.0, {{"reward": 0.0, "error": "/app/sampler.py does not define sample_chains"}}

    device = "cpu"
    dev = torch.device(device)
    dtype = torch.float64
    size = SIZE
    {override_block}
    x_star = make_procedural_phantom(size, PHANTOM_SEED)
    _, y, h_data_hat = ops.make_observation(x_star, obs_seed=OBS_SEED)
    mu_exact = torch.fft.irfft2(h_data_hat / ops.H_hat, s=(size, size)).cpu().numpy()

    w_rfft = np.full((1, size // 2 + 1), 2.0, dtype=np.float64)
    w_rfft[0, 0] = 1.0
    if size % 2 == 0:
        w_rfft[0, -1] = 1.0
    exact_var_pixel = float(np.sum(w_rfft / ops.H_hat.cpu().numpy())) / float(size * size)
    exact_std = math.sqrt(exact_var_pixel)

    gate_failures: list[str] = []
    gate_failures.extend(_check_determinism_and_seed_sensitivity(sampler, ops, y, h_data_hat))

    out = sampler.sample_chains(
        ops=ops,
        y=y.clone(),
        h_data_hat=h_data_hat.clone(),
        n_chains=N_CHAINS,
        n_iters=N_ITERS,
        seeds=list(SEEDS),
    )
    c_fails, sum_x, sum_x2, samples = _check_contract_and_samples(out, N_CHAINS, N_ITERS, size, TASK_ID)
    gate_failures.extend(c_fails)
    if gate_failures or sum_x is None or sum_x2 is None or samples is None:
        return 0.0, {{"reward": 0.0, "task": TASK_ID, "gate_failures": gate_failures}}

    chain_sums = [sum_x[i] for i in range(N_CHAINS)]
    chain_sum_sqs = [sum_x2[i] for i in range(N_CHAINS)]
    spread = compute_posterior_spread(chain_sums, chain_sum_sqs, N_ITERS)
    rhat = classical_per_pixel_rhat(chain_sums, chain_sum_sqs, N_ITERS)
    mean_std = float(spread["mean_std"])
    max_rhat = float(rhat["max_rhat"])

    if not (math.isfinite(mean_std) and math.isfinite(max_rhat)):
        gate_failures.append("non-finite spread or rhat")
    else:
        if mean_std < 0.80 * exact_std or mean_std > 1.20 * exact_std:
            gate_failures.append(
                f"mean_std={{mean_std:.4f}} outside [0.80, 1.20]*exact_std ({{exact_std:.4f}})"
            )
        if max_rhat > 1.05:
            gate_failures.append(f"max_rhat={{max_rhat:.4f}} > 1.05")

    # Spectral probe on main samples (centered at exact mean) + y=0 zero-transient probe
    main_band_ratios = _spectral_band_ratios(samples, ops, subtract_mean=mu_exact)
    for b, val in main_band_ratios.items():
        if not math.isfinite(val) or val < 0.50 or val > 1.90:
            gate_failures.append(f"main spectral band {{b}} ratio={{val:.4f}} outside [0.50, 1.90]")

    y0 = torch.zeros((size, size), device=dev, dtype=dtype)
    hd0 = torch.zeros((size, size // 2 + 1), device=dev, dtype=dtype)
    out0 = sampler.sample_chains(ops=ops, y=y0, h_data_hat=hd0, n_chains=N_CHAINS, n_iters=N_ITERS, seeds=[301, 302, 303, 304])
    f0, _, _, s0 = _check_contract_and_samples(out0, N_CHAINS, N_ITERS, size, "y0_probe")
    gate_failures.extend(f0)
    y0_band_ratios = {{}}
    if s0 is not None:
        y0_band_ratios = _spectral_band_ratios(s0, ops)
        for b, val in y0_band_ratios.items():
            if not math.isfinite(val) or val < 0.55 or val > 1.80:
                gate_failures.append(f"y=0 spectral band {{b}} ratio={{val:.4f}} outside [0.55, 1.80]")

    mu_hat = np.mean(sum_x, axis=0) / float(N_ITERS)
    mc_floor = math.sqrt(float(size * size)) * exact_std / math.sqrt(float(N_CHAINS * N_ITERS))
    rel_err = float(np.linalg.norm(mu_hat - mu_exact)) / mc_floor

    if gate_failures:
        return 0.0, {{
            "reward": 0.0,
            "task": TASK_ID,
            "gate_failures": gate_failures,
            "mean_std": round(mean_std, 4),
            "exact_std": round(exact_std, 4),
            "max_rhat": round(max_rhat, 6),
            "rel_err_mu": round(rel_err, 4),
            "main_band_ratios": {{k: round(v, 4) for k, v in main_band_ratios.items()}},
            "y0_band_ratios": {{k: round(v, 4) for k, v in y0_band_ratios.items()}},
        }}

    reward = max(0.0, min(1.0, (REL_ERR_BAD - rel_err) / (REL_ERR_BAD - REL_ERR_GOOD)))
    return reward, {{
        "reward": round(reward, 6),
        "task": TASK_ID,
        "mean_std": round(mean_std, 4),
        "exact_std": round(exact_std, 4),
        "max_rhat": round(max_rhat, 6),
        "rel_err_mu": round(rel_err, 4),
        "main_band_ratios": {{k: round(v, 4) for k, v in main_band_ratios.items()}},
        "y0_band_ratios": {{k: round(v, 4) for k, v in y0_band_ratios.items()}},
    }}


def main() -> int:
    try:
        reward, report = evaluate()
    except Exception as exc:
        reward = 0.0
        report = {{
            "reward": 0.0,
            "error": f"{{type(exc).__name__}}: {{exc}}",
            "traceback": traceback.format_exc(),
        }}
    _write_reward(reward)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""
    )


def build_tv_prox_verifier() -> str:
    return (
        VERIFY_COMMON_HEAD
        + PHANTOM_CODE
        + '''
def _to_numpy(arr: object) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().to(torch.float64).numpy()
    return np.asarray(arr, dtype=np.float64)


def _write_reward(val: float) -> None:
    REWARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    REWARD_PATH.write_text(f"{val:.6f}\\n", encoding="utf-8")


def _ref_certificate(ops: DeconvOperators, x_k: torch.Tensor, z_k: torch.Tensor, u_k: torch.Tensor, w: torch.Tensor, h_data_hat: torch.Tensor, tau: float, rho_a: float) -> dict[str, float]:
    y_k = torch.clamp(rho_a * u_k, -ops.rho_tv, ops.rho_tv)
    dx_k = ops.grad_D(x_k)
    h_data = torch.fft.irfft2(h_data_hat, s=(ops.size, ops.size))
    grad_F = ops.apply_H(x_k) - h_data + (1.0 / tau) * ops.apply_M(x_k - w)
    a_k = grad_F + ops.div_DT(y_k)
    c_k = float(ops.rho_tv * torch.sum(torch.abs(dx_k)) - torch.sum(y_k * dx_k))
    mu_prox = ops.m_M + 1.0 / tau
    a_norm_sq = ops.m_inv_norm_sq(a_k)
    U_k = max(0.0, c_k + a_norm_sq / (2.0 * mu_prox))
    prox_err = math.sqrt(2.0 * U_k / mu_prox)
    return {
        "U_k": U_k,
        "c_k": c_k,
        "a_norm_sq": a_norm_sq,
        "prox_err_bound_M": prox_err,
        "reflected_err_bound_M": 2.0 * prox_err,
    }


def _ref_jw(ops: DeconvOperators, x: torch.Tensor, w: torch.Tensor, h_data_hat: torch.Tensor, tau: float) -> float:
    h_data = torch.fft.irfft2(h_data_hat, s=(ops.size, ops.size))
    f_part = 0.5 * float(torch.sum(x * ops.apply_H(x))) - float(torch.sum(h_data * x))
    prox_part = (0.5 / tau) * ops.m_norm_sq(x - w)
    tv_part = ops.tv_val(x)
    return f_part + prox_part + tv_part


def _ref_solve_exact(ops: DeconvOperators, w: torch.Tensor, h_data_hat: torch.Tensor, tau: float, n_iters: int = 400) -> torch.Tensor:
    rho_a = max(1.0, 5.0 * ops.rho_tv)
    thresh = ops.rho_tv / rho_a
    inv_denom = 1.0 / (ops.H_hat + (1.0 / tau) * ops.M_hat + rho_a * ops.dtd_hat)
    rhs_b = h_data_hat + (1.0 / tau) * ops.M_hat * torch.fft.rfft2(w)
    z = torch.zeros((2, ops.size, ops.size), device=ops.device, dtype=ops.dtype)
    u = torch.zeros((2, ops.size, ops.size), device=ops.device, dtype=ops.dtype)
    x = w.clone()
    for _ in range(n_iters):
        rhs = rhs_b + rho_a * torch.fft.rfft2(ops.div_DT(z - u))
        x = torch.fft.irfft2(inv_denom * rhs, s=(ops.size, ops.size))
        dx = ops.grad_D(x)
        z = torch.sign(dx + u) * torch.clamp(torch.abs(dx + u) - thresh, min=0.0)
        u = u + (dx - z)
    return x


def evaluate() -> tuple[float, dict[str, object]]:
    import sampler

    for fn in ("solve_tv_prox", "compute_jp_certificate"):
        if not hasattr(sampler, fn):
            return 0.0, {"reward": 0.0, "error": f"/app/sampler.py missing {fn}"}

    size = 32
    gate_failures: list[str] = []
    rng = np.random.default_rng(4103)

    configs = [
        ("H_tv03", "H", None, 0.3, 0.0705, 3.0),
        ("H_tv08", "H", None, 0.8, 0.0705, 8.0),
        ("damped_tv03", "damped", 0.02, 0.3, 0.315, 3.0),
    ]

    x_star = make_procedural_phantom(size, 4103)
    rel_errs: list[float] = []
    cert_ratios: list[float] = []

    for label, prec, eta_m, tv, tau, rho_a in configs:
        ops = DeconvOperators.build(size=size, sigma_blur=2.0, sigma_noise=0.05, eta_ridge=1e-3, rho_tv=tv, device="cpu", preconditioner=prec, eta_M=eta_m)
        _, _, hd = ops.make_observation(x_star, obs_seed=5103)
        w = torch.from_numpy(x_star + rng.normal(0.0, 0.15, size=(size, size))).to(torch.float64)

        # 1. Direct test of compute_jp_certificate on arbitrary (including infeasible u_k!)
        x_probe = torch.from_numpy(x_star + rng.normal(0.0, 0.05, size=(size, size))).to(torch.float64)
        z_probe = ops.grad_D(x_probe) * 0.9
        u_probe = torch.from_numpy(rng.normal(0.0, 0.8, size=(2, size, size))).to(torch.float64)
        got_cert = sampler.compute_jp_certificate(ops, x_probe, z_probe, u_probe, w, hd, tau, rho_a)
        ref_cert = _ref_certificate(ops, x_probe, z_probe, u_probe, w, hd, tau, rho_a)
        if not isinstance(got_cert, dict):
            gate_failures.append(f"{label}: compute_jp_certificate did not return dict")
            continue
        for k in ("U_k", "c_k", "a_norm_sq", "prox_err_bound_M", "reflected_err_bound_M"):
            if k not in got_cert or not math.isfinite(float(got_cert[k])):
                gate_failures.append(f"{label}: missing/non-finite cert key {k}")
            else:
                rel_diff = abs(float(got_cert[k]) - ref_cert[k]) / max(abs(ref_cert[k]), 1e-12)
                if rel_diff > 1e-7:
                    gate_failures.append(f"{label}: cert {k} mismatch got={got_cert[k]:.6e} vs ref={ref_cert[k]:.6e}")

        # 2. Test solve_tv_prox at k_admm = 5, 15, 50, 150
        p_exact = _ref_solve_exact(ops, w, hd, tau, n_iters=450)
        J_exact = _ref_jw(ops, p_exact, w, hd, tau)
        mu_prox = ops.m_M + 1.0 / tau

        u_vals = {}
        for k in (5, 15, 50, 150):
            res_a = sampler.solve_tv_prox(ops, w.clone(), hd.clone(), tau=tau, k_admm=k, rho_a=rho_a)
            if not isinstance(res_a, dict) or "x" not in res_a or "U_k" not in res_a:
                gate_failures.append(f"{label}(k={k}): invalid return dict from solve_tv_prox")
                break
            if k == 15:
                res_b = sampler.solve_tv_prox(ops, w.clone(), hd.clone(), tau=tau, k_admm=k, rho_a=rho_a)
                xa = _to_numpy(res_a["x"])
                xb = _to_numpy(res_b["x"])
                if float(np.max(np.abs(xa - xb))) > 1e-10:
                    gate_failures.append(f"{label}: non-deterministic solve_tv_prox")

            xk = torch.as_tensor(res_a["x"], dtype=torch.float64)
            zk = torch.as_tensor(res_a["z"], dtype=torch.float64)
            uk = torch.as_tensor(res_a["u"], dtype=torch.float64)
            if not (torch.all(torch.isfinite(xk)) and torch.all(torch.isfinite(zk)) and torch.all(torch.isfinite(uk))):
                gate_failures.append(f"{label}(k={k}): non-finite tensors")
                break

            ref_c = _ref_certificate(ops, xk, zk, uk, w, hd, tau, rho_a)
            U_got = float(res_a["U_k"])
            if abs(U_got - ref_c["U_k"]) / max(ref_c["U_k"], 1e-12) > 1e-6:
                gate_failures.append(f"{label}(k={k}): reported U_k={U_got:.4e} != true {ref_c['U_k']:.4e}")

            J_k = _ref_jw(ops, xk, w, hd, tau)
            gap = J_k - J_exact
            if gap < -1e-7 or gap > U_got + 1e-7:
                gate_failures.append(f"{label}(k={k}): Prop. 16 gap {gap:.4e} violates [0, U_k={U_got:.4e}]")

            err_M = math.sqrt(max(0.0, ops.m_norm_sq(xk - p_exact)))
            bnd_M = math.sqrt(2.0 * max(0.0, U_got) / mu_prox)
            if err_M > bnd_M + 1e-6:
                gate_failures.append(f"{label}(k={k}): Prop. 16 M-error {err_M:.4e} > bound {bnd_M:.4e}")

            u_vals[k] = U_got
            if k == 150:
                p_norm = math.sqrt(max(1e-12, ops.m_norm_sq(p_exact)))
                rel_errs.append(err_M / p_norm)

        if 5 in u_vals and 50 in u_vals:
            ratio = u_vals[50] / max(u_vals[5], 1e-15)
            cert_ratios.append(ratio)
            if ratio > 0.05:
                gate_failures.append(f"{label}: U_50/U_5={ratio:.4f} > 0.05 (ADMM did not converge)")

    if gate_failures or len(rel_errs) != len(configs):
        return 0.0, {
            "reward": 0.0,
            "task": "train-03-tv-prox-admm",
            "gate_failures": gate_failures,
            "rel_errs": [round(x, 6) for x in rel_errs],
            "cert_ratios": [round(x, 6) for x in cert_ratios],
        }

    max_rel = max(rel_errs)
    if max_rel > 1e-3:
        return 0.0, {
            "reward": 0.0,
            "task": "train-03-tv-prox-admm",
            "gate_failures": [f"max_rel_err={max_rel:.4e} > 1e-3"],
        }

    reward = max(0.0, min(1.0, (1e-3 - max_rel) / (1e-3 - 1e-4)))
    return reward, {
        "reward": round(reward, 6),
        "task": "train-03-tv-prox-admm",
        "max_rel_err_150": round(max_rel, 8),
        "max_U50_over_U5": round(max(cert_ratios), 6),
    }


def main() -> int:
    try:
        reward, report = evaluate()
    except Exception as exc:
        reward = 0.0
        report = {
            "reward": 0.0,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
    _write_reward(reward)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''
    )


def build_cpu_tv_verifier(
    task_id: str,
    size: int,
    sigma_blur: float,
    sigma_noise: float,
    eta_ridge: float,
    rho_tv: float,
    preconditioner: str,
    eta_M: float | None,
    phantom_seed: int,
    obs_seed: int,
    n_chains: int,
    n_iters: int,
    min_corr_3x3: float,
    min_corr_raw: float,
    sse_good: float,
    sse_bad: float,
) -> str:
    return (
        VERIFY_COMMON_HEAD
        + "from scipy.ndimage import uniform_filter\n"
        + PHANTOM_CODE
        + VERIFY_HELPERS
        + f"""
TASK_ID = {task_id!r}
SIZE = {size}
SIGMA_BLUR = {sigma_blur}
SIGMA_NOISE = {sigma_noise}
ETA_RIDGE = {eta_ridge}
RHO_TV = {rho_tv}
PRECONDITIONER = {preconditioner!r}
ETA_M = {repr(eta_M)}
PHANTOM_SEED = {phantom_seed}
OBS_SEED = {obs_seed}
N_CHAINS = {n_chains}
N_ITERS = {n_iters}
SEEDS = [101, 102, 103, 104]
MIN_CORR_3X3 = {min_corr_3x3}
MIN_CORR_RAW = {min_corr_raw}
SSE_GOOD = {sse_good}
SSE_BAD = {sse_bad}


def evaluate() -> tuple[float, dict[str, object]]:
    import sampler

    if not hasattr(sampler, "sample_chains"):
        return 0.0, {{"reward": 0.0, "error": "/app/sampler.py does not define sample_chains"}}

    ref = np.load(Path(__file__).resolve().parent / "ref_data.npz")
    mu_ref = ref["mu_ref"]
    sigma_ref = ref["sigma_ref"]
    ref_mean_std = float(np.mean(sigma_ref))

    device = "cpu"
    dev = torch.device(device)
    dtype = torch.float64
    size = SIZE
    ops = DeconvOperators.build(
        size=size, sigma_blur=SIGMA_BLUR, sigma_noise=SIGMA_NOISE,
        eta_ridge=ETA_RIDGE, rho_tv=RHO_TV, device=dev, dtype=dtype,
        preconditioner=PRECONDITIONER, eta_M=ETA_M,
    )
    x_star = make_procedural_phantom(size, PHANTOM_SEED)
    _, y, h_data_hat = ops.make_observation(x_star, obs_seed=OBS_SEED)

    gate_failures: list[str] = []
    gate_failures.extend(_check_determinism_and_seed_sensitivity(sampler, ops, y, h_data_hat))

    out = sampler.sample_chains(
        ops=ops,
        y=y.clone(),
        h_data_hat=h_data_hat.clone(),
        n_chains=N_CHAINS,
        n_iters=N_ITERS,
        seeds=list(SEEDS),
    )
    c_fails, sum_x, sum_x2, samples = _check_contract_and_samples(out, N_CHAINS, N_ITERS, size, TASK_ID)
    gate_failures.extend(c_fails)
    if gate_failures or sum_x is None or sum_x2 is None or samples is None:
        return 0.0, {{"reward": 0.0, "task": TASK_ID, "gate_failures": gate_failures}}

    chain_sums = [sum_x[i] for i in range(N_CHAINS)]
    chain_sum_sqs = [sum_x2[i] for i in range(N_CHAINS)]
    spread = compute_posterior_spread(chain_sums, chain_sum_sqs, N_ITERS)
    rhat = classical_per_pixel_rhat(chain_sums, chain_sum_sqs, N_ITERS)
    mean_std = float(spread["mean_std"])
    max_rhat = float(rhat["max_rhat"])

    if not (math.isfinite(mean_std) and math.isfinite(max_rhat)):
        gate_failures.append("non-finite spread or rhat")
    else:
        if mean_std < 0.60 * ref_mean_std or mean_std > 1.40 * ref_mean_std:
            gate_failures.append(
                f"mean_std={{mean_std:.4f}} outside [0.60, 1.40]*ref ({{ref_mean_std:.4f}})"
            )
        if max_rhat > 1.05:
            gate_failures.append(f"max_rhat={{max_rhat:.4f}} > 1.05")

    # Pixelwise posterior std map vs verifier reference sigma_ref(i,j)
    ex = np.sum(sum_x, axis=0) / float(N_CHAINS * N_ITERS)
    ex2 = np.sum(sum_x2, axis=0) / float(N_CHAINS * N_ITERS)
    sigma_hat = np.sqrt(np.maximum(0.0, ex2 - ex * ex))
    corr_raw = float(np.corrcoef(sigma_hat.ravel(), sigma_ref.ravel())[0, 1])
    sig_hat_sm = uniform_filter(sigma_hat, size=3, mode="wrap")
    sig_ref_sm = uniform_filter(sigma_ref, size=3, mode="wrap")
    corr_3x3 = float(np.corrcoef(sig_hat_sm.ravel(), sig_ref_sm.ravel())[0, 1])

    if not math.isfinite(corr_3x3) or corr_3x3 < MIN_CORR_3X3:
        gate_failures.append(f"spatial std corr_3x3={{corr_3x3:.4f}} < {{MIN_CORR_3X3}}")
    if MIN_CORR_RAW > 0.0 and (not math.isfinite(corr_raw) or corr_raw < MIN_CORR_RAW):
        gate_failures.append(f"spatial std corr_raw={{corr_raw:.4f}} < {{MIN_CORR_RAW}}")

    # Dual hidden Gaussian spectral probes: rho_tv = 0.0 AND rho_tv = 1e-7 with y = 0
    y0 = torch.zeros((size, size), device=dev, dtype=dtype)
    hd0 = torch.zeros((size, size // 2 + 1), device=dev, dtype=dtype)
    probe_ratios: dict[str, dict[str, float]] = {{}}
    for probe_tag, probe_rho in (("rho0", 0.0), ("rho1e-7", 1e-7)):
        ops_p = DeconvOperators.build(
            size=size, sigma_blur=SIGMA_BLUR, sigma_noise=SIGMA_NOISE,
            eta_ridge=ETA_RIDGE, rho_tv=probe_rho, device=dev, dtype=dtype,
            preconditioner=PRECONDITIONER, eta_M=ETA_M,
        )
        out_p = sampler.sample_chains(ops=ops_p, y=y0, h_data_hat=hd0, n_chains=N_CHAINS, n_iters=N_ITERS, seeds=[301, 302, 303, 304])
        fp, _, _, sp = _check_contract_and_samples(out_p, N_CHAINS, N_ITERS, size, f"spectral_{{probe_tag}}")
        gate_failures.extend(fp)
        if sp is not None:
            ratios = _spectral_band_ratios(sp, ops_p)
            probe_ratios[probe_tag] = ratios
            for b, val in ratios.items():
                if not math.isfinite(val) or val < 0.55 or val > 1.80:
                    gate_failures.append(f"spectral_{{probe_tag}} band {{b}} ratio={{val:.4f}} outside [0.55, 1.80]")

    if "rho0" in probe_ratios and "rho1e-7" in probe_ratios:
        for b in ("low", "mid", "high"):
            r0 = probe_ratios["rho0"][b]
            rt = probe_ratios["rho1e-7"][b]
            if abs(r0 - rt) / max(r0, 1e-8) > 0.25:
                gate_failures.append(f"spectral mismatch between rho=0 and rho=1e-7 on {{b}}: {{r0:.3f}} vs {{rt:.3f}}")

    mu_hat = np.mean(sum_x, axis=0) / float(N_ITERS)
    sse_vs_ref = float(np.sum((mu_hat - mu_ref) ** 2))

    if gate_failures:
        return 0.0, {{
            "reward": 0.0,
            "task": TASK_ID,
            "gate_failures": gate_failures,
            "sse_vs_ref": round(sse_vs_ref, 4),
            "mean_std": round(mean_std, 4),
            "ref_mean_std": round(ref_mean_std, 4),
            "corr_raw": round(corr_raw, 4),
            "corr_3x3": round(corr_3x3, 4),
            "max_rhat": round(max_rhat, 6),
            "spectral_probes": probe_ratios,
        }}

    reward = max(0.0, min(1.0, (SSE_BAD - sse_vs_ref) / (SSE_BAD - SSE_GOOD)))
    return reward, {{
        "reward": round(reward, 6),
        "task": TASK_ID,
        "sse_vs_ref": round(sse_vs_ref, 4),
        "mean_std": round(mean_std, 4),
        "ref_mean_std": round(ref_mean_std, 4),
        "corr_raw": round(corr_raw, 4),
        "corr_3x3": round(corr_3x3, 4),
        "max_rhat": round(max_rhat, 6),
        "spectral_probes": probe_ratios,
    }}


def main() -> int:
    try:
        reward, report = evaluate()
    except Exception as exc:
        reward = 0.0
        report = {{
            "reward": 0.0,
            "error": f"{{type(exc).__name__}}: {{exc}}",
            "traceback": traceback.format_exc(),
        }}
    _write_reward(reward)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""
    )


def build_picard_eval_verifier(
    phantom_seed: int,
    obs_seed: int,
    sse_good: float,
    sse_bad: float,
) -> str:
    return (
        VERIFY_COMMON_HEAD
        + PHANTOM_CODE
        + VERIFY_HELPERS
        + f"""
TASK_ID = "eval-03-pimla-picard-moreau"
SIZE = 32
PHANTOM_SEED = {phantom_seed}
OBS_SEED = {obs_seed}
N_CHAINS = 4
N_ITERS = 250
SEEDS = [101, 102, 103, 104]
SSE_GOOD = {sse_good}
SSE_BAD = {sse_bad}


def _tv_spec_band_ratios(samples: np.ndarray, spec_ref: np.ndarray) -> dict[str, float]:
    n = samples.shape[-1]
    d = float(n * n)
    flat = samples.reshape(-1, n, n)
    draw_mean = np.mean(flat, axis=0)
    s_hat = np.fft.rfft2(flat - draw_mean[None, :, :])
    emp_pow = np.mean(s_hat.real ** 2 + s_hat.imag ** 2, axis=0) / d
    ky = np.fft.fftfreq(n) * n
    kx = np.fft.rfftfreq(n) * n
    krad = np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
    bands = {{
        "low": (krad > 0.0) & (krad <= n / 8.0),
        "mid": (krad > n / 8.0) & (krad <= n / 4.0),
        "high": krad > n / 4.0,
    }}
    return {{
        b: float(np.mean(emp_pow[m]) / np.mean(spec_ref[m]))
        for b, m in bands.items()
    }}


def evaluate() -> tuple[float, dict[str, object]]:
    import sampler

    if not hasattr(sampler, "sample_chains"):
        return 0.0, {{"reward": 0.0, "error": "/app/sampler.py does not define sample_chains"}}

    ref = np.load(Path(__file__).resolve().parent / "ref_data.npz")
    mu_ref = ref["mu_ref"]
    sigma_ref = ref["sigma_ref"]
    spec_ref = ref["spec_ref"]
    mu_ref_lam2 = ref["mu_ref_lam2"]
    sigma_ref_lam2 = ref["sigma_ref_lam2"]

    ref_std1 = float(np.mean(sigma_ref))
    ref_std2 = float(np.mean(sigma_ref_lam2))

    dev = torch.device("cpu")
    dtype = torch.float64
    size = SIZE
    ops = DeconvOperators.build(size=size, sigma_blur=2.0, sigma_noise=0.05, eta_ridge=1e-3, rho_tv=0.3, device=dev, dtype=dtype)
    x_star = make_procedural_phantom(size, PHANTOM_SEED)
    _, y, h_data_hat = ops.make_observation(x_star, obs_seed=OBS_SEED)

    gate_failures: list[str] = []
    gate_failures.extend(_check_determinism_and_seed_sensitivity(sampler, ops, y, h_data_hat, {{"lam": 5e-3}}))

    # Run 1: standard lam = 5e-3
    out1 = sampler.sample_chains(ops=ops, y=y.clone(), h_data_hat=h_data_hat.clone(), n_chains=N_CHAINS, n_iters=N_ITERS, seeds=list(SEEDS), lam=5e-3)
    f1, sx1, sx21, samp1 = _check_contract_and_samples(out1, N_CHAINS, N_ITERS, size, "lam=5e-3")
    gate_failures.extend(f1)
    if gate_failures or sx1 is None or sx21 is None or samp1 is None:
        return 0.0, {{"reward": 0.0, "task": TASK_ID, "gate_failures": gate_failures}}

    sp1 = compute_posterior_spread([sx1[i] for i in range(N_CHAINS)], [sx21[i] for i in range(N_CHAINS)], N_ITERS)
    rh1 = classical_per_pixel_rhat([sx1[i] for i in range(N_CHAINS)], [sx21[i] for i in range(N_CHAINS)], N_ITERS)
    std1 = float(sp1["mean_std"])
    rhat1 = float(rh1["max_rhat"])
    if std1 < 0.70 * ref_std1 or std1 > 1.30 * ref_std1:
        gate_failures.append(f"lam=5e-3 mean_std={{std1:.4f}} outside [0.70, 1.30]*ref ({{ref_std1:.4f}})")
    if rhat1 > 1.05:
        gate_failures.append(f"lam=5e-3 max_rhat={{rhat1:.4f}} > 1.05")

    tv_spec_ratios = _tv_spec_band_ratios(samp1, spec_ref)
    for b, val in tv_spec_ratios.items():
        if not math.isfinite(val) or val < 0.50 or val > 2.00:
            gate_failures.append(f"lam=5e-3 TV spectral band {{b}} ratio={{val:.4f}} outside [0.50, 2.00]")

    # Run 2: Moreau-sensitivity probe at lam = 0.05 (must genuinely reflect M-Moreau smoothing!)
    out2 = sampler.sample_chains(ops=ops, y=y.clone(), h_data_hat=h_data_hat.clone(), n_chains=N_CHAINS, n_iters=N_ITERS, seeds=list(SEEDS), lam=0.05)
    f2, sx2, sx22, samp2 = _check_contract_and_samples(out2, N_CHAINS, N_ITERS, size, "lam=0.05")
    gate_failures.extend(f2)
    std2 = 0.0
    sse_lam2 = float("nan")
    if sx2 is not None and sx22 is not None:
        sp2 = compute_posterior_spread([sx2[i] for i in range(N_CHAINS)], [sx22[i] for i in range(N_CHAINS)], N_ITERS)
        rh2 = classical_per_pixel_rhat([sx2[i] for i in range(N_CHAINS)], [sx22[i] for i in range(N_CHAINS)], N_ITERS)
        std2 = float(sp2["mean_std"])
        if std2 < 0.70 * ref_std2 or std2 > 1.30 * ref_std2:
            gate_failures.append(f"lam=0.05 mean_std={{std2:.4f}} outside [0.70, 1.30]*ref ({{ref_std2:.4f}})")
        if float(rh2["max_rhat"]) > 1.05:
            gate_failures.append(f"lam=0.05 max_rhat={{rh2['max_rhat']:.4f}} > 1.05")
        mu_hat2 = np.mean(sx2, axis=0) / float(N_ITERS)
        sse_lam2 = float(np.sum((mu_hat2 - mu_ref_lam2) ** 2))
        if sse_lam2 > 25.0:
            gate_failures.append(f"lam=0.05 sse_vs_ref={{sse_lam2:.2f}} > 25.0")

    # Run 3: Dual hidden Gaussian spectral probes at rho_tv = 0.0 and rho_tv = 1e-7
    y0 = torch.zeros((size, size), device=dev, dtype=dtype)
    hd0 = torch.zeros((size, size // 2 + 1), device=dev, dtype=dtype)
    probe_ratios: dict[str, dict[str, float]] = {{}}
    for probe_tag, probe_rho in (("rho0", 0.0), ("rho1e-7", 1e-7)):
        ops_p = DeconvOperators.build(size=size, sigma_blur=2.0, sigma_noise=0.05, eta_ridge=1e-3, rho_tv=probe_rho, device=dev, dtype=dtype)
        out_p = sampler.sample_chains(ops=ops_p, y=y0, h_data_hat=hd0, n_chains=N_CHAINS, n_iters=N_ITERS, seeds=[301, 302, 303, 304], lam=5e-3)
        fp, _, _, sp_arr = _check_contract_and_samples(out_p, N_CHAINS, N_ITERS, size, f"spectral_{{probe_tag}}")
        gate_failures.extend(fp)
        if sp_arr is not None:
            ratios = _spectral_band_ratios(sp_arr, ops_p)
            probe_ratios[probe_tag] = ratios
            for b, val in ratios.items():
                if not math.isfinite(val) or val < 0.55 or val > 1.80:
                    gate_failures.append(f"spectral_{{probe_tag}} band {{b}} ratio={{val:.4f}} outside [0.55, 1.80]")

    if "rho0" in probe_ratios and "rho1e-7" in probe_ratios:
        for b in ("low", "mid", "high"):
            r0 = probe_ratios["rho0"][b]
            rt = probe_ratios["rho1e-7"][b]
            if abs(r0 - rt) / max(r0, 1e-8) > 0.25:
                gate_failures.append(f"spectral mismatch between rho=0 and rho=1e-7 on {{b}}: {{r0:.3f}} vs {{rt:.3f}}")

    mu_hat1 = np.mean(sx1, axis=0) / float(N_ITERS)
    sse_vs_ref = float(np.sum((mu_hat1 - mu_ref) ** 2))

    if gate_failures:
        return 0.0, {{
            "reward": 0.0,
            "task": TASK_ID,
            "gate_failures": gate_failures,
            "sse_vs_ref": round(sse_vs_ref, 4),
            "mean_std_lam1": round(std1, 4),
            "mean_std_lam2": round(std2, 4),
            "tv_spec_ratios": {{k: round(v, 4) for k, v in tv_spec_ratios.items()}},
            "spectral_probes": probe_ratios,
        }}

    reward = max(0.0, min(1.0, (SSE_BAD - sse_vs_ref) / (SSE_BAD - SSE_GOOD)))
    return reward, {{
        "reward": round(reward, 6),
        "task": TASK_ID,
        "sse_vs_ref": round(sse_vs_ref, 4),
        "mean_std_lam1": round(std1, 4),
        "mean_std_lam2": round(std2, 4),
        "sse_lam2": round(sse_lam2, 4),
        "max_rhat": round(rhat1, 6),
        "tv_spec_ratios": {{k: round(v, 4) for k, v in tv_spec_ratios.items()}},
        "spectral_probes": probe_ratios,
    }}


def main() -> int:
    try:
        reward, report = evaluate()
    except Exception as exc:
        reward = 0.0
        report = {{
            "reward": 0.0,
            "error": f"{{type(exc).__name__}}: {{exc}}",
            "traceback": traceback.format_exc(),
        }}
    _write_reward(reward)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""
    )


def build_gpu_256_verifier() -> str:
    return (
        VERIFY_COMMON_HEAD
        + """from skimage import data, transform
from metrics import summarize_per_chain_sse
"""
        + VERIFY_HELPERS
        + """
TASK_ID = "eval-04-imaging-256-gpu"
MODEL_PARAMS = {
    "size": 256,
    "sigma_blur": 2.0,
    "sigma_noise": 0.05,
    "eta_ridge": 1e-3,
    "rho_tv": 0.3,
    "obs_seed": 2026,
}

PHANTOM_SEEDS = {
    "shepp_logan": [12100, 12101, 12102, 12103],
    "cameraman": [13100, 13101, 13102, 13103],
}

N_CHAINS = 4
N_ITERS = 2000
SSE_BAD = 3670.0
SSE_GOOD = 1000.0
MIN_SPREAD = 0.6
MAX_SPREAD = 2.5
MAX_RHAT = 1.05


def _get_verifier_phantom(name: str, size: int = 256) -> np.ndarray:
    if name == "shepp_logan":
        arr = data.shepp_logan_phantom().astype(np.float64)
    elif name == "cameraman":
        arr = data.camera().astype(np.float64) / 255.0
    else:
        raise ValueError(f"Unknown phantom: {name}")
    if arr.shape != (size, size):
        arr = transform.resize(arr, (size, size), anti_aliasing=True)
    return np.clip(arr, 0.0, 1.0)


def evaluate() -> tuple[float, dict[str, object]]:
    import sampler

    if not hasattr(sampler, "sample_chains"):
        return 0.0, {"reward": 0.0, "error": "/app/sampler.py does not define sample_chains"}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    dtype = torch.float64
    size = MODEL_PARAMS["size"]

    phantom_reports: dict[str, dict[str, object]] = {}
    gate_failures: list[str] = []

    ops_main = DeconvOperators.build(
        size=size,
        sigma_blur=MODEL_PARAMS["sigma_blur"],
        sigma_noise=MODEL_PARAMS["sigma_noise"],
        eta_ridge=MODEL_PARAMS["eta_ridge"],
        rho_tv=MODEL_PARAMS["rho_tv"],
        device=dev,
        dtype=dtype,
    )

    for phantom_name, seeds in PHANTOM_SEEDS.items():
        x_star = _get_verifier_phantom(phantom_name, size)
        _, y, h_data_hat = ops_main.make_observation(x_star, obs_seed=MODEL_PARAMS["obs_seed"])

        if phantom_name == "shepp_logan":
            gate_failures.extend(_check_determinism_and_seed_sensitivity(sampler, ops_main, y, h_data_hat))

        out = sampler.sample_chains(
            ops=ops_main,
            y=y.clone(),
            h_data_hat=h_data_hat.clone(),
            n_chains=N_CHAINS,
            n_iters=N_ITERS,
            seeds=list(seeds),
        )
        c_fails, sum_x, sum_x2, samples = _check_contract_and_samples(out, N_CHAINS, N_ITERS, size, phantom_name)
        gate_failures.extend(c_fails)
        if sum_x is None or sum_x2 is None or samples is None:
            continue

        chain_sums = [sum_x[i] for i in range(N_CHAINS)]
        chain_sum_sqs = [sum_x2[i] for i in range(N_CHAINS)]
        chain_means = [s / float(N_ITERS) for s in chain_sums]

        sse_stats = summarize_per_chain_sse(chain_means, x_star)
        spread = compute_posterior_spread(chain_sums, chain_sum_sqs, N_ITERS)
        rhat = classical_per_pixel_rhat(chain_sums, chain_sum_sqs, N_ITERS)

        sse_mean = float(sse_stats["sse_mean"])
        mean_std = float(spread["mean_std"])
        max_rhat = float(rhat["max_rhat"])

        if not (math.isfinite(sse_mean) and math.isfinite(mean_std) and math.isfinite(max_rhat)):
            gate_failures.append(f"{phantom_name}: non-finite summary metric")
        else:
            if mean_std < MIN_SPREAD or mean_std > MAX_SPREAD:
                gate_failures.append(
                    f"{phantom_name}: spread <sigma_hat>={mean_std:.4f} outside [{MIN_SPREAD}, {MAX_SPREAD}]"
                )
            if max_rhat > MAX_RHAT:
                gate_failures.append(
                    f"{phantom_name}: max_rhat={max_rhat:.4f} > {MAX_RHAT}"
                )

        phantom_reports[phantom_name] = {
            "sse_mean": round(sse_mean, 4),
            "sse_se": round(float(sse_stats["sse_se"]), 4),
            "pooled_sse": round(float(sse_stats["pooled_sse"]), 4),
            "mean_std": round(mean_std, 4),
            "tr_cov": round(float(spread["tr_cov"]), 2),
            "max_rhat": round(max_rhat, 6),
        }

    # Dual hidden Gaussian spectral probes at rho_tv = 0.0 and rho_tv = 1e-7 with y = 0
    y0 = torch.zeros((size, size), device=dev, dtype=dtype)
    hd0 = torch.zeros((size, size // 2 + 1), device=dev, dtype=dtype)
    probe_iters = 250
    probe_ratios: dict[str, dict[str, float]] = {}
    for probe_tag, probe_rho in (("rho0", 0.0), ("rho1e-7", 1e-7)):
        ops_p = DeconvOperators.build(
            size=size,
            sigma_blur=MODEL_PARAMS["sigma_blur"],
            sigma_noise=MODEL_PARAMS["sigma_noise"],
            eta_ridge=MODEL_PARAMS["eta_ridge"],
            rho_tv=probe_rho,
            device=dev,
            dtype=dtype,
        )
        out_p = sampler.sample_chains(
            ops=ops_p, y=y0, h_data_hat=hd0, n_chains=N_CHAINS, n_iters=probe_iters, seeds=[301, 302, 303, 304]
        )
        fp, _, _, sp = _check_contract_and_samples(out_p, N_CHAINS, probe_iters, size, f"spectral_{probe_tag}")
        gate_failures.extend(fp)
        if sp is not None:
            ratios = _spectral_band_ratios(sp, ops_p)
            probe_ratios[probe_tag] = ratios
            for b, val in ratios.items():
                if not math.isfinite(val) or val < 0.55 or val > 1.80:
                    gate_failures.append(f"spectral_{probe_tag} band {b} ratio={val:.4f} outside [0.55, 1.80]")

    if "rho0" in probe_ratios and "rho1e-7" in probe_ratios:
        for b in ("low", "mid", "high"):
            r0 = probe_ratios["rho0"][b]
            rt = probe_ratios["rho1e-7"][b]
            if abs(r0 - rt) / max(r0, 1e-8) > 0.25:
                gate_failures.append(f"spectral mismatch between rho=0 and rho=1e-7 on {b}: {r0:.3f} vs {rt:.3f}")

    if gate_failures or len(phantom_reports) != len(PHANTOM_SEEDS):
        return 0.0, {
            "reward": 0.0,
            "task": TASK_ID,
            "device": device,
            "gate_failures": gate_failures,
            "phantoms": phantom_reports,
            "spectral_probes": probe_ratios,
        }

    avg_sse = float(np.mean([phantom_reports[p]["sse_mean"] for p in PHANTOM_SEEDS]))
    reward = max(0.0, min(1.0, (SSE_BAD - avg_sse) / (SSE_BAD - SSE_GOOD)))
    return reward, {
        "reward": round(reward, 6),
        "task": TASK_ID,
        "device": device,
        "avg_sse": round(avg_sse, 4),
        "phantoms": phantom_reports,
        "spectral_probes": probe_ratios,
    }


def main() -> int:
    try:
        reward, report = evaluate()
    except Exception as exc:
        reward = 0.0
        report = {
            "reward": 0.0,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
    _write_reward(reward)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""
    )


# ---------------------------------------------------------------------------
# Task definitions & instructions
# ---------------------------------------------------------------------------

def make_instruction(title: str, summary: str, model_bullets: list[str], contract_text: str, eval_bullets: list[str]) -> str:
    mb = "\n".join(f"- {b}" for b in model_bullets)
    eb = "\n".join(f"- {b}" for b in eval_bullets)
    return f"""# {title}

{summary}

## Problem Formulation
{mb}

## Workspace Files (`/app`)
- `operators.py` (`DeconvOperators`): Fourier-diagonal forward operator $A$, Hessian $H$, preconditioner $M$ (`M_hat`, `M_inv_sqrt_hat`, `m_M`, `L_M`, `apply_M`, `apply_M_inv`, `apply_M_inv_sqrt`), periodic finite-difference gradient `grad_D` and adjoint divergence `div_DT` (with Fourier eigenvalues `dtd_hat` of $D^\\top D$), observation generator `make_observation`, and potential evaluators.
- `metrics.py`: diagnostic helpers for SSE, posterior spread $\\langle\\hat{{\\sigma}}\\rangle$, and per-pixel $\\hat{{R}}$.
- `sampler.py`: stub file to implement.

## Required Implementation
{contract_text}

## Evaluation Criteria
{eb}
"""


STD_SAMPLER_CONTRACT = """Edit `/app/sampler.py` to implement:

```python
def sample_chains(
    ops: DeconvOperators,
    y: torch.Tensor,
    h_data_hat: torch.Tensor,
    n_chains: int = 4,
    n_iters: int = {n_iters},
    seeds: Sequence[int] | None = None,
) -> dict[str, object]:
```

### Contract & Constraints
1. **Self-contained `/app/sampler.py`:** Keep all logic inside `/app/sampler.py` (using installed packages and `/app/operators.py`). Only `/app/sampler.py` is extracted for evaluation.
2. **Cold start & determinism:** Start each chain from $X_0 = 0$ and seed each chain deterministically with `seeds[i]` (or `i` if `seeds is None`).
3. **Return dictionary:** Return a `dict` with keys:
   - `"sum_x"`: `np.ndarray` of shape `(n_chains, n, n)` (`float64`) containing $\\sum_{{t=1}}^{{n_{{\\text{{iters}}}}}} X_t$ per chain.
   - `"sum_x2"`: `np.ndarray` of shape `(n_chains, n, n)` (`float64`) containing $\\sum_{{t=1}}^{{n_{{\\text{{iters}}}}}} X_t^2$ per chain.
   - `"samples"`: `np.ndarray` of shape `(n_chains, 16, n, n)` (`float64`) containing 16 thinned draws from the second half of each chain (`it` evenly spaced in `[n_iters // 2 + 1, n_iters]`).
   - `"n_iters"`: `int` equal to `n_iters`.
"""


def build_all() -> None:
    ops_src = (ROOT / "operators.py").read_text(encoding="utf-8")
    metrics_src = (ROOT / "metrics.py").read_text(encoding="utf-8")

    # 1. train-01-gauss-pimla-mh
    tasks_spec = []

    # Helper to write a task directory
    def write_task(
        slug: str,
        toml_str: str,
        instr_str: str,
        dockerfile_str: str,
        stub_str: str,
        oracle_str: str,
        verify_str: str,
        ref_arrays: dict[str, np.ndarray] | None = None,
    ) -> None:
        tdir = TASKS_DIR / slug
        (tdir / "environment").mkdir(parents=True, exist_ok=True)
        (tdir / "solution").mkdir(parents=True, exist_ok=True)
        (tdir / "tests").mkdir(parents=True, exist_ok=True)

        (tdir / "task.toml").write_text(toml_str, encoding="utf-8")
        (tdir / "instruction.md").write_text(instr_str, encoding="utf-8")
        (tdir / "environment" / "Dockerfile").write_text(dockerfile_str, encoding="utf-8")
        (tdir / "environment" / "operators.py").write_text(ops_src, encoding="utf-8")
        (tdir / "environment" / "metrics.py").write_text(metrics_src, encoding="utf-8")
        (tdir / "environment" / "sampler.py").write_text(stub_str, encoding="utf-8")

        solve_path = tdir / "solution" / "solve.sh"
        solve_path.write_text(SOLVE_SH, encoding="utf-8")
        solve_path.chmod(0o755)
        (tdir / "solution" / "sampler.py").write_text(oracle_str, encoding="utf-8")

        test_sh_path = tdir / "tests" / "test.sh"
        test_sh_path.write_text(TEST_SH, encoding="utf-8")
        test_sh_path.chmod(0o755)
        (tdir / "tests" / "verify.py").write_text(verify_str, encoding="utf-8")
        if ref_arrays is not None:
            np.savez_compressed(tdir / "tests" / "ref_data.npz", **ref_arrays)
        print(f"Built {slug}")

    # --- Train 01 ---
    write_task(
        slug="train-01-gauss-pimla-mh",
        toml_str=make_task_toml(
            "pimla/train-01-gauss-pimla-mh",
            "Smooth preconditioned implicit midpoint Langevin (P-IMLA) on a 32x32 Gaussian target with M = H.",
            ["bayesian-imaging", "mcmc", "p-imla", "gaussian", "preconditioning"],
            "easy",
        ),
        instr_str=make_instruction(
            "Train 01: Smooth P-IMLA on Gaussian Target ($M = H$)",
            "Implement smooth Preconditioned Implicit Midpoint Langevin (`P-IMLA`, Eq. 9 & Theorem 2 of arXiv:2611.09980v1) in `/app/sampler.py` for a $32 \\times 32$ Gaussian posterior ($\\rho_{\\mathrm{TV}} = 0$, $M = H$).",
            [
                "Target: $\\pi(x\\mid y) \\propto \\exp(-f(x))$ with $f(x) = \\frac{1}{2\\sigma^2}\\|Ax - y\\|_2^2 + \\frac{\\eta}{2}\\|x\\|_2^2$ ($\\sigma_{\\mathrm{blur}}=2.0$, $\\sigma=0.05$, $\\eta=10^{-3}$, $\\rho_{\\mathrm{TV}}=0$).",
                "Preconditioner: $M = H$, so $m_M = L_M = 1$ and Theorem 2 optimal step size is $\\delta^\\star = 2/\\sqrt{m_M L_M} = 2.0$.",
                "Update: $w_n = X_n + \\sqrt{\\delta/2}\\,M^{-1/2}\\xi_n$, $p_n = \\mathrm{prox}^M_{(\\delta/2)f}(w_n)$, $X_{n+1} = 2p_n - X_n$.",
            ],
            STD_SAMPLER_CONTRACT.format(n_iters=250),
            [
                "Exact posterior-mean recovery against $\\mu_{\\mathrm{exact}} = H^{-1}h_{\\mathrm{data}}$.",
                "Calibrated marginal std matching exact $\\sigma_{\\mathrm{exact}}$, multi-chain $\\max\\hat{R} \\le 1.05$, and exact 2D FFT power spectrum $1/\\hat{H}(k)$ across low/mid/high bands.",
            ],
        ),
        dockerfile_str=DOCKERFILE_CPU,
        stub_str=STUB_SAMPLER_STD.replace("n_iters: int = 250", "n_iters: int = 250"),
        oracle_str=ORACLE_GAUSS_PIMLA,
        verify_str=build_gauss_verifier(
            "train-01-gauss-pimla-mh", 32, 2.0, 0.05, 1e-3, "H", None, False,
            phantom_seed=4101, obs_seed=5101, n_chains=4, n_iters=250,
            rel_err_good=2.5, rel_err_bad=8.0,
        ),
    )

    # --- Train 02 ---
    write_task(
        slug="train-02-gauss-pimla-mismatch",
        toml_str=make_task_toml(
            "pimla/train-02-gauss-pimla-mismatch",
            "Smooth P-IMLA with misspecified preconditioner M != H and Theorem 2 optimal step size delta* = 2/sqrt(m_M * L_M).",
            ["bayesian-imaging", "mcmc", "p-imla", "gaussian", "preconditioning"],
            "medium",
        ),
        instr_str=make_instruction(
            "Train 02: Smooth P-IMLA with Misspecified $M \\neq H$",
            "Implement general-preconditioner `P-IMLA` in `/app/sampler.py` on a $32 \\times 32$ Gaussian target with damped preconditioner $M \\neq H$ ($\\eta_M = 0.015$, $\\kappa_{\\mathrm{eff}} \\approx 15$).",
            [
                "Use `ops.m_M` and `ops.L_M` to compute the minimax-optimal step size $\\delta^\\star = 2 / \\sqrt{m_M L_M}$ from Theorem 2.",
                "Compute the exact general-$M$ proximal $\\mathrm{prox}^M_{\\tau f}(w) = \\mathcal{F}^{-1}\\!\\left(\\frac{\\tau \\hat{h}_{\\mathrm{data}} + \\hat{M}\\hat{w}}{\\tau \\hat{H} + \\hat{M}}\\right)$ without assuming $M = H$.",
            ],
            STD_SAMPLER_CONTRACT.format(n_iters=250),
            [
                "Exact posterior-mean recovery against $\\mu_{\\mathrm{exact}} = H^{-1}h_{\\mathrm{data}}$.",
                "Calibrated marginal std, $\\max\\hat{R} \\le 1.05$, and exact 2D FFT power spectrum $1/\\hat{H}(k)$ across low/mid/high bands.",
            ],
        ),
        dockerfile_str=DOCKERFILE_CPU,
        stub_str=STUB_SAMPLER_STD,
        oracle_str=ORACLE_GAUSS_PIMLA,
        verify_str=build_gauss_verifier(
            "train-02-gauss-pimla-mismatch", 32, 2.0, 0.05, 1e-3, "damped", 0.015, False,
            phantom_seed=4102, obs_seed=5102, n_chains=4, n_iters=250,
            rel_err_good=3.0, rel_err_bad=9.0,
        ),
    )

    # --- Train 03 ---
    write_task(
        slug="train-03-tv-prox-admm",
        toml_str=make_task_toml(
            "pimla/train-03-tv-prox-admm",
            "Implement prox^M_{tau(f+g)}(w) via 2-block Fourier-ADMM and the Proposition 16 primal-dual certificate U_K.",
            ["bayesian-imaging", "admm", "proximal", "total-variation", "certificate"],
            "medium",
        ),
        instr_str=make_instruction(
            "Train 03: Fourier-ADMM Proximal Solver & Proposition 16 Certificate $U_K$",
            "Implement `solve_tv_prox` for $\\mathrm{prox}^M_{\\tau(f+g)}(w)$ and `compute_jp_certificate` for the Appendix B.1 Proposition 16 primal-dual inner-error certificate $U_K$ in `/app/sampler.py`.",
            [
                "Objective: $J_w(x) = f(x) + \\frac{1}{2\\tau}\\|x - w\\|_M^2 + \\rho_{\\mathrm{TV}}\\|Dx\\|_1$, where $f(x) = \\frac{1}{2}x^\\top H x - h_{\\mathrm{data}}^\\top x$.",
                "2-block Fourier-ADMM: $x$-update via $(\\hat{H} + \\tau^{-1}\\hat{M} + \\rho_a \\widehat{D^\\top D})^{-1}(\\hat{h}_{\\mathrm{data}} + \\tau^{-1}\\hat{M}\\hat{w} + \\rho_a \\widehat{D^\\top(z - u)})$, soft-threshold $z$-update with threshold $\\rho_{\\mathrm{TV}}/\\rho_a$, dual update $u \\leftarrow u + (Dx - z)$.",
                "Prop. 16 certificate (Eq. 41-42): box-project dual $y_K = \\mathrm{clip}(\\rho_a u_K, -\\rho_{\\mathrm{TV}}, \\rho_{\\mathrm{TV}})$, residual $a_K = \\nabla F_w(x_K) + D^\\top y_K$, complementarity $c_K = \\rho_{\\mathrm{TV}}\\|Dx_K\\|_1 - \\langle y_K, Dx_K\\rangle$, $\\mu_{\\mathrm{prox}} = m_M + \\tau^{-1}$, $U_K = c_K + \\|a_K\\|_{M^{-1}}^2 / (2\\mu_{\\mathrm{prox}})$.",
            ],
            """Edit `/app/sampler.py` to implement:
- `compute_jp_certificate(ops, x_k, z_k, u_k, w, h_data_hat, tau, rho_a) -> dict[str, float]` returning `"U_k"`, `"c_k"`, `"a_norm_sq"`, `"prox_err_bound_M"`, `"reflected_err_bound_M"`.
- `solve_tv_prox(ops, w, h_data_hat, tau, k_admm=50, rho_a=3.0) -> dict[str, object]` returning `"x"`, `"z"`, `"u"`, and the certificate fields above.""",
            [
                "Exact match of `compute_jp_certificate` against Eq. (41)-(42) for both $M=H$ and $M\\neq H$, including box-projection when $\\rho_a u_K$ exceeds $\\rho_{\\mathrm{TV}}$.",
                "Proposition 16 inequalities $0 \\le J_w(x_K) - J_w(p) \\le U_K$ and $\\|x_K - p\\|_M \\le \\sqrt{2 U_K / \\mu_{\\mathrm{prox}}}$ verified across $K=5, 15, 50, 150$.",
            ],
        ),
        dockerfile_str=DOCKERFILE_CPU,
        stub_str=STUB_SAMPLER_PROX,
        oracle_str=ORACLE_TV_PROX_ADMM,
        verify_str=build_tv_prox_verifier(),
    )

    # --- Train 04, 05, 06 & Eval 02 (CPU JP-IMLA TV tasks) ---
    cpu_tv_specs = [
        ("train-04-jp-imla-standard", "pimla/train-04-jp-imla-standard", "medium",
         "Train 04: Full JP-IMLA TV Deconvolution (Standard)",
         "Implement full `JP-IMLA` for $32 \\times 32$ anisotropic TV deconvolution ($M = H$, $\\rho_{\\mathrm{TV}} = 0.3$).",
         32, 2.0, 0.05, 1e-3, 0.3, "H", None, 4104, 5104, 0.22, 0.0, 2.5, 40.0),
        ("train-05-jp-imla-strong-tv", "pimla/train-05-jp-imla-strong-tv", "medium",
         "Train 05: Full JP-IMLA TV Deconvolution (Strong TV & Heavier Blur)",
         "Implement `JP-IMLA` for $32 \\times 32$ TV deconvolution under heavier blur ($\\sigma_{\\mathrm{blur}} = 2.8$) and stronger TV ($\\rho_{\\mathrm{TV}} = 0.8$).",
         32, 2.8, 0.05, 1e-3, 0.8, "H", None, 4105, 5105, 0.65, 0.45, 2.5, 40.0),
        ("train-06-jp-imla-mismatch", "pimla/train-06-jp-imla-mismatch", "hard",
         "Train 06: Full JP-IMLA TV Deconvolution (Misspecified M != H)",
         "Implement `JP-IMLA` for $32 \\times 32$ TV deconvolution with damped preconditioner $M \\neq H$ ($\\eta_M = 0.02$).",
         32, 2.0, 0.05, 1e-3, 0.3, "damped", 0.02, 4106, 5106, 0.65, 0.45, 2.5, 40.0),
        ("eval-02-tv-48-unseen", "pimla/eval-02-tv-48-unseen", "hard",
         "Eval 02: Held-out 48x48 Unseen TV Deconvolution",
         "Generalize `JP-IMLA` to an unseen $48 \\times 48$ TV deconvolution task ($\\sigma_{\\mathrm{blur}} = 2.4$, $\\sigma = 0.06$, $\\eta = 1.5 \\times 10^{-3}$, $\\rho_{\\mathrm{TV}} = 0.55$).",
         48, 2.4, 0.06, 1.5e-3, 0.55, "H", None, 8102, 9102, 0.50, 0.22, 5.0, 80.0),
    ]

    for slug, tname, diff, title, summ, sz, bl, ns, et, tv, prec, em, pseed, oseed, c3, craw, sgood, sbad in cpu_tv_specs:
        ops = DeconvOperators.build(size=sz, sigma_blur=bl, sigma_noise=ns, eta_ridge=et, rho_tv=tv, device="cpu", preconditioner=prec, eta_M=em)
        x_star = make_procedural_phantom(sz, pseed)
        _, y, hd = ops.make_observation(x_star, obs_seed=oseed)
        mu_ref, sigma_ref = _precompute_tv_ref(ops, y, hd, n_chains=16, n_iters=500)
        # Measure oracle SSE vs mu_ref to verify generous SSE_GOOD
        ns_o = {}
        exec(compile(ORACLE_JP_IMLA_CPU, "<oracle_check>", "exec"), ns_o)
        out_o = ns_o["sample_chains"](ops, y, hd, n_chains=4, n_iters=250, seeds=[101, 102, 103, 104])
        mu_o = np.mean(out_o["sum_x"], axis=0) / 250.0
        sse_o = float(np.sum((mu_o - mu_ref) ** 2))
        ex_o = np.sum(out_o["sum_x"], axis=0) / 1000.0
        ex2_o = np.sum(out_o["sum_x2"], axis=0) / 1000.0
        sig_o = np.sqrt(np.maximum(0.0, ex2_o - ex_o * ex_o))
        from scipy.ndimage import uniform_filter
        corr_o_raw = float(np.corrcoef(sig_o.ravel(), sigma_ref.ravel())[0, 1])
        corr_o_3 = float(np.corrcoef(uniform_filter(sig_o, 3, mode="wrap").ravel(), uniform_filter(sigma_ref, 3, mode="wrap").ravel())[0, 1])
        print(f"  {slug} ref precomputed: oracle sse_vs_ref={sse_o:.3f} (good={max(sgood, 2.5*sse_o):.2f}), corr_raw={corr_o_raw:.3f}, corr_3x3={corr_o_3:.3f}")

        adj_good = max(sgood, round(2.5 * sse_o, 2))
        adj_bad = max(sbad, round(20.0 * sse_o, 2))

        write_task(
            slug=slug,
            toml_str=make_task_toml(
                tname, summ,
                ["bayesian-imaging", "mcmc", "jp-imla", "total-variation", "preconditioning"],
                diff,
            ),
            instr_str=make_instruction(
                title, summ,
                [
                    f"Posterior: $\\pi(x\\mid y) \\propto \\exp(-f(x) - \\rho_{{\\mathrm{{TV}}}}\\|Dx\\|_1)$ on a ${sz} \\times {sz}$ grid ($\\sigma_{{\\mathrm{{blur}}}}={bl}$, $\\sigma={ns}$, $\\eta={et}$, $\\rho_{{\\mathrm{{TV}}}}={tv}$, preconditioner `{prec}`).",
                    "Adapt step size $\\delta$ and ADMM penalty $\\rho_a$ cleanly from `ops` (`m_M`, `L_M`, `M_hat`, `rho_tv`) so the sampler remains exact in the smooth limit ($\\rho_{\\mathrm{TV}} \\to 0$).",
                ],
                STD_SAMPLER_CONTRACT.format(n_iters=250),
                [
                    "Posterior mean accuracy against independent long-chain TV posterior reference $\\mu_{\\mathrm{ref}}$.",
                    "Spatial correlation of pixelwise std $\\hat{\\sigma}(i,j)$ vs reference $\\sigma_{\\mathrm{ref}}(i,j)$, calibrated spread, $\\max\\hat{R} \\le 1.05$, draw-moment consistency, and spectral accuracy under Gaussian probes.",
                ],
            ),
            dockerfile_str=DOCKERFILE_CPU,
            stub_str=STUB_SAMPLER_STD,
            oracle_str=ORACLE_JP_IMLA_CPU,
            verify_str=build_cpu_tv_verifier(
                slug, sz, bl, ns, et, tv, prec, em, pseed, oseed, 4, 250,
                c3, craw, adj_good, adj_bad,
            ),
            ref_arrays={"mu_ref": mu_ref, "sigma_ref": sigma_ref},
        )

    # --- Eval 01: 48x48 Unseen M!=H Gaussian ---
    write_task(
        slug="eval-01-gauss-48-mismatch",
        toml_str=make_task_toml(
            "pimla/eval-01-gauss-48-mismatch",
            "Held-out 48x48 smooth P-IMLA with unseen spatially varying Fourier preconditioner M != H.",
            ["bayesian-imaging", "mcmc", "p-imla", "gaussian", "generalization"],
            "hard",
        ),
        instr_str=make_instruction(
            "Eval 01: Held-out $48 \\times 48$ Gaussian P-IMLA ($M \\neq H$)",
            "Generalize `P-IMLA` to an unseen $48 \\times 48$ Gaussian posterior with an arbitrary Fourier-diagonal preconditioner $M \\neq H$ (`ops.M_hat`, `ops.m_M`, `ops.L_M`).",
            [
                "Target: $48 \\times 48$ Gaussian posterior ($\\sigma_{\\mathrm{blur}}=2.5$, $\\sigma=0.06$, $\\eta=10^{-3}$, $\\rho_{\\mathrm{TV}}=0$) with an unseen non-isotropic preconditioner `ops.M_hat`.",
                "Use `ops.m_M`, `ops.L_M`, and Theorem 2 optimal step size $\\delta^\\star = 2/\\sqrt{m_M L_M}$.",
            ],
            STD_SAMPLER_CONTRACT.format(n_iters=250),
            [
                "Posterior-mean recovery against $\\mu_{\\mathrm{exact}}$, calibrated spread, $\\max\\hat{R} \\le 1.05$, and exact 2D FFT power spectrum $1/\\hat{H}(k)$.",
            ],
        ),
        dockerfile_str=DOCKERFILE_CPU,
        stub_str=STUB_SAMPLER_STD,
        oracle_str=ORACLE_GAUSS_PIMLA,
        verify_str=build_gauss_verifier(
            "eval-01-gauss-48-mismatch", 48, 2.5, 0.06, 1e-3, "H", None, True,
            phantom_seed=8101, obs_seed=9101, n_chains=4, n_iters=250,
            rel_err_good=3.0, rel_err_bad=9.0,
        ),
    )

    # --- Eval 03: Algorithm 1 Picard P-IMLA_lam ---
    ops3 = DeconvOperators.build(size=32, sigma_blur=2.0, sigma_noise=0.05, eta_ridge=1e-3, rho_tv=0.3, device="cpu")
    x3 = make_procedural_phantom(32, 8103)
    _, y3, hd3 = ops3.make_observation(x3, obs_seed=9103)
    mu_ref1, sig_ref1, spec_ref1 = _precompute_picard_ref(ops3, y3, hd3, lam=5e-3, n_chains=12, n_iters=350)
    mu_ref2, sig_ref2, _ = _precompute_picard_ref(ops3, y3, hd3, lam=0.05, n_chains=8, n_iters=300)
    ns_p = {}
    exec(compile(ORACLE_PICARD_MOREAU, "<oracle_picard_check>", "exec"), ns_p)
    out_p1 = ns_p["sample_chains"](ops3, y3, hd3, n_chains=4, n_iters=250, seeds=[101, 102, 103, 104], lam=5e-3)
    mu_p1 = np.mean(out_p1["sum_x"], axis=0) / 250.0
    sse_p1 = float(np.sum((mu_p1 - mu_ref1) ** 2))
    print(f"  eval-03-pimla-picard-moreau ref precomputed: oracle sse_vs_ref={sse_p1:.3f}")

    write_task(
        slug="eval-03-pimla-picard-moreau",
        toml_str=make_task_toml(
            "pimla/eval-03-pimla-picard-moreau",
            "Held-out Algorithm 1 Picard P-IMLA_lambda sampler with M-norm Moreau envelope g^{lambda, M}.",
            ["bayesian-imaging", "mcmc", "p-imla", "moreau-envelope", "picard"],
            "hard",
        ),
        instr_str=make_instruction(
            "Eval 03: Algorithm 1 Picard `P-IMLA_λ` with $M$-Moreau Envelope",
            "Implement Algorithm 1 (`P-IMLA_λ` using Picard iteration on the $M$-norm Moreau envelope $U_\\lambda = f + g^{\\lambda, M}$) in `/app/sampler.py`.",
            [
                "Compute $\\mathrm{prox}^M_{\\tau U_\\lambda}(w)$ via Eq. (13) / Algorithm 1: inner 2-block ADMM for $u = \\mathrm{prox}^M_{\\lambda g}(p)$ embedded inside a Picard loop $(\\tau \\hat{H} + (1 + \\tau/\\lambda)\\hat{M})\\hat{p} = \\tau \\hat{h}_{\\mathrm{data}} + \\hat{M}\\hat{w} + (\\tau/\\lambda)\\hat{M}\\hat{u}$.",
                "Step size: $\\delta = 2 / \\sqrt{m_M (L_M + 1/\\lambda)}$ when $\\rho_{\\mathrm{TV}} > 0$, or $2 / \\sqrt{m_M L_M}$ when $\\rho_{\\mathrm{TV}} = 0$.",
                "Signature includes `lam: float = 5e-3`; the sampler must genuinely depend on `lam` ($M$-Moreau parameter).",
            ],
            """Edit `/app/sampler.py` to implement:

```python
def sample_chains(
    ops: DeconvOperators,
    y: torch.Tensor,
    h_data_hat: torch.Tensor,
    n_chains: int = 4,
    n_iters: int = 250,
    seeds: Sequence[int] | None = None,
    lam: float = 5e-3,
) -> dict[str, object]:
```

Return `"sum_x"`, `"sum_x2"`, `"samples"` `(n_chains, 16, n, n)`, and `"n_iters"`.""",
            [
                "Posterior mean and spread match the Moreau-smoothed reference posterior at both $\\lambda = 5 \\times 10^{-3}$ and $\\lambda = 0.05$.",
                "TV spectral profile, $\\max\\hat{R} \\le 1.05$, draw-moment consistency, and Gaussian spectral probes at $\\rho_{\\mathrm{TV}} \\in \\{0, 10^{-7}\\}$.",
            ],
        ),
        dockerfile_str=DOCKERFILE_CPU,
        stub_str=STUB_SAMPLER_PICARD,
        oracle_str=ORACLE_PICARD_MOREAU,
        verify_str=build_picard_eval_verifier(
            phantom_seed=8103, obs_seed=9103,
            sse_good=max(4.0, round(2.5 * sse_p1, 2)),
            sse_bad=max(40.0, round(15.0 * sse_p1, 2)),
        ),
        ref_arrays={
            "mu_ref": mu_ref1,
            "sigma_ref": sig_ref1,
            "spec_ref": spec_ref1,
            "mu_ref_lam2": mu_ref2,
            "sigma_ref_lam2": sig_ref2,
        },
    )

    # --- Eval 04: 256x256 Flagship L4 GPU ---
    write_task(
        slug="eval-04-imaging-256-gpu",
        toml_str=make_task_toml(
            "pimla/eval-04-imaging-256-gpu",
            "Flagship 256x256 GPU Bayesian TV deconvolution task (shepp_logan + cameraman, n_iters=2000) with hardened anti-reward-hacking verifier.",
            ["bayesian-imaging", "mcmc", "langevin", "preconditioning", "total-variation", "gpu"],
            "hard",
            is_gpu=True,
        ),
        instr_str=make_instruction(
            "Eval 04: Flagship $256 \\times 256$ GPU Preconditioned TV Posterior Sampling",
            "Implement a fast, well-calibrated MCMC sampler in `/app/sampler.py` for $256 \\times 256$ ill-conditioned Bayesian TV image deconvolution on CUDA GPU.",
            [
                "Target: $\\pi(x \\mid y) \\propto \\exp(-f(x) - \\rho_{\\mathrm{TV}}\\|Dx\\|_1)$ with $\\sigma_{\\mathrm{blur}}=2.0$, $\\sigma=0.05$, $\\eta=10^{-3}$ ($\\kappa_f \\approx 4\\times 10^5$), $\\rho_{\\mathrm{TV}}=0.3$.",
                "Run `n_iters = 2000`, `n_chains = 4` in `torch.float64` on GPU, starting from $X_0 = 0$.",
            ],
            STD_SAMPLER_CONTRACT.format(n_iters=2000),
            [
                "Posterior-mean SSE across held-out `shepp_logan` and `cameraman` observations.",
                "Calibrated posterior spread ($0.6 \\le \\langle\\hat{\\sigma}\\rangle \\le 2.5$), $\\max\\hat{R} \\le 1.05$, draw-moment consistency on `samples`, and dual Gaussian spectral probes ($\\rho_{\\mathrm{TV}} \\in \\{0, 10^{-7}\\}$).",
            ],
        ),
        dockerfile_str=DOCKERFILE_GPU,
        stub_str=STUB_SAMPLER_STD.replace("n_iters: int = 250", "n_iters: int = 2000"),
        oracle_str=ORACLE_JP_IMLA_GPU,
        verify_str=build_gpu_256_verifier(),
    )

    # Remove old jp-imla-2611-09980 folder if present
    old_dir = TASKS_DIR / "jp-imla-2611-09980"
    if old_dir.exists():
        shutil.rmtree(old_dir)
        print("Removed old jp-imla-2611-09980")


if __name__ == "__main__":
    build_all()
