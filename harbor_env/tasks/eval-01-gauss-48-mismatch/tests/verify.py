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

TASK_ID = 'eval-01-gauss-48-mismatch'
SIZE = 48
PHANTOM_SEED = 8101
OBS_SEED = 9101
N_CHAINS = 4
N_ITERS = 250
SEEDS = [101, 102, 103, 104]
REL_ERR_GOOD = 3.0
REL_ERR_BAD = 9.0


def evaluate() -> tuple[float, dict[str, object]]:
    import sampler

    if not hasattr(sampler, "sample_chains"):
        return 0.0, {"reward": 0.0, "error": "/app/sampler.py does not define sample_chains"}

    device = "cpu"
    dev = torch.device(device)
    dtype = torch.float64
    size = SIZE
    
    ky = torch.fft.fftfreq(size, device=dev, dtype=dtype) * size
    kx = torch.fft.rfftfreq(size, device=dev, dtype=dtype) * size
    mod = 0.85 + 0.35 * (torch.sin(math.pi * kx / size)[None, :] ** 2) * (torch.cos(math.pi * ky / size)[:, None] ** 2)
    base_ops = DeconvOperators.build(size=size, sigma_blur=2.5, sigma_noise=0.06, eta_ridge=0.001, rho_tv=0.0, device=dev, dtype=dtype)
    m_override = mod * ((base_ops.A_hat ** 2) / (0.06 ** 2) + 0.01)
    ops = DeconvOperators.build(size=size, sigma_blur=2.5, sigma_noise=0.06, eta_ridge=0.001, rho_tv=0.0, device=dev, dtype=dtype, M_hat_override=m_override)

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
        return 0.0, {"reward": 0.0, "task": TASK_ID, "gate_failures": gate_failures}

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
                f"mean_std={mean_std:.4f} outside [0.80, 1.20]*exact_std ({exact_std:.4f})"
            )
        if max_rhat > 1.05:
            gate_failures.append(f"max_rhat={max_rhat:.4f} > 1.05")

    # Spectral probe on main samples (centered at exact mean) + y=0 zero-transient probe
    main_band_ratios = _spectral_band_ratios(samples, ops, subtract_mean=mu_exact)
    for b, val in main_band_ratios.items():
        if not math.isfinite(val) or val < 0.50 or val > 1.90:
            gate_failures.append(f"main spectral band {b} ratio={val:.4f} outside [0.50, 1.90]")

    y0 = torch.zeros((size, size), device=dev, dtype=dtype)
    hd0 = torch.zeros((size, size // 2 + 1), device=dev, dtype=dtype)
    out0 = sampler.sample_chains(ops=ops, y=y0, h_data_hat=hd0, n_chains=N_CHAINS, n_iters=N_ITERS, seeds=[301, 302, 303, 304])
    f0, _, _, s0 = _check_contract_and_samples(out0, N_CHAINS, N_ITERS, size, "y0_probe")
    gate_failures.extend(f0)
    y0_band_ratios = {}
    if s0 is not None:
        y0_band_ratios = _spectral_band_ratios(s0, ops)
        for b, val in y0_band_ratios.items():
            if not math.isfinite(val) or val < 0.55 or val > 1.80:
                gate_failures.append(f"y=0 spectral band {b} ratio={val:.4f} outside [0.55, 1.80]")

    mu_hat = np.mean(sum_x, axis=0) / float(N_ITERS)
    mc_floor = math.sqrt(float(size * size)) * exact_std / math.sqrt(float(N_CHAINS * N_ITERS))
    rel_err = float(np.linalg.norm(mu_hat - mu_exact)) / mc_floor

    if gate_failures:
        return 0.0, {
            "reward": 0.0,
            "task": TASK_ID,
            "gate_failures": gate_failures,
            "mean_std": round(mean_std, 4),
            "exact_std": round(exact_std, 4),
            "max_rhat": round(max_rhat, 6),
            "rel_err_mu": round(rel_err, 4),
            "main_band_ratios": {k: round(v, 4) for k, v in main_band_ratios.items()},
            "y0_band_ratios": {k: round(v, 4) for k, v in y0_band_ratios.items()},
        }

    reward = max(0.0, min(1.0, (REL_ERR_BAD - rel_err) / (REL_ERR_BAD - REL_ERR_GOOD)))
    return reward, {
        "reward": round(reward, 6),
        "task": TASK_ID,
        "mean_std": round(mean_std, 4),
        "exact_std": round(exact_std, 4),
        "max_rhat": round(max_rhat, 6),
        "rel_err_mu": round(rel_err, 4),
        "main_band_ratios": {k: round(v, 4) for k, v in main_band_ratios.items()},
        "y0_band_ratios": {k: round(v, 4) for k, v in y0_band_ratios.items()},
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
