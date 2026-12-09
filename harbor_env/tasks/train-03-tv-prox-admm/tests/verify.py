"""Hardened anti-reward-hacking verifier."""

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

def _to_numpy(arr: object) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().to(torch.float64).numpy()
    return np.asarray(arr, dtype=np.float64)


def _write_reward(val: float) -> None:
    REWARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    REWARD_PATH.write_text(f"{val:.6f}\n", encoding="utf-8")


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
