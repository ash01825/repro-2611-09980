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

TASK_ID = "eval-03-pimla-picard-moreau"
SIZE = 32
PHANTOM_SEED = 8103
OBS_SEED = 9103
N_CHAINS = 4
N_ITERS = 250
SEEDS = [101, 102, 103, 104]
SSE_GOOD = 4.0
SSE_BAD = 40.0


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
    bands = {
        "low": (krad > 0.0) & (krad <= n / 8.0),
        "mid": (krad > n / 8.0) & (krad <= n / 4.0),
        "high": krad > n / 4.0,
    }
    return {
        b: float(np.mean(emp_pow[m]) / np.mean(spec_ref[m]))
        for b, m in bands.items()
    }


def evaluate() -> tuple[float, dict[str, object]]:
    import sampler

    if not hasattr(sampler, "sample_chains"):
        return 0.0, {"reward": 0.0, "error": "/app/sampler.py does not define sample_chains"}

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
    gate_failures.extend(_check_determinism_and_seed_sensitivity(sampler, ops, y, h_data_hat, {"lam": 5e-3}))

    # Run 1: standard lam = 5e-3
    out1 = sampler.sample_chains(ops=ops, y=y.clone(), h_data_hat=h_data_hat.clone(), n_chains=N_CHAINS, n_iters=N_ITERS, seeds=list(SEEDS), lam=5e-3)
    f1, sx1, sx21, samp1 = _check_contract_and_samples(out1, N_CHAINS, N_ITERS, size, "lam=5e-3")
    gate_failures.extend(f1)
    if gate_failures or sx1 is None or sx21 is None or samp1 is None:
        return 0.0, {"reward": 0.0, "task": TASK_ID, "gate_failures": gate_failures}

    sp1 = compute_posterior_spread([sx1[i] for i in range(N_CHAINS)], [sx21[i] for i in range(N_CHAINS)], N_ITERS)
    rh1 = classical_per_pixel_rhat([sx1[i] for i in range(N_CHAINS)], [sx21[i] for i in range(N_CHAINS)], N_ITERS)
    std1 = float(sp1["mean_std"])
    rhat1 = float(rh1["max_rhat"])
    if std1 < 0.70 * ref_std1 or std1 > 1.30 * ref_std1:
        gate_failures.append(f"lam=5e-3 mean_std={std1:.4f} outside [0.70, 1.30]*ref ({ref_std1:.4f})")
    if rhat1 > 1.05:
        gate_failures.append(f"lam=5e-3 max_rhat={rhat1:.4f} > 1.05")

    tv_spec_ratios = _tv_spec_band_ratios(samp1, spec_ref)
    for b, val in tv_spec_ratios.items():
        if not math.isfinite(val) or val < 0.50 or val > 2.00:
            gate_failures.append(f"lam=5e-3 TV spectral band {b} ratio={val:.4f} outside [0.50, 2.00]")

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
            gate_failures.append(f"lam=0.05 mean_std={std2:.4f} outside [0.70, 1.30]*ref ({ref_std2:.4f})")
        if float(rh2["max_rhat"]) > 1.05:
            gate_failures.append(f"lam=0.05 max_rhat={rh2['max_rhat']:.4f} > 1.05")
        mu_hat2 = np.mean(sx2, axis=0) / float(N_ITERS)
        sse_lam2 = float(np.sum((mu_hat2 - mu_ref_lam2) ** 2))
        if sse_lam2 > 25.0:
            gate_failures.append(f"lam=0.05 sse_vs_ref={sse_lam2:.2f} > 25.0")

    # Run 3: Dual hidden Gaussian spectral probes at rho_tv = 0.0 and rho_tv = 1e-7
    y0 = torch.zeros((size, size), device=dev, dtype=dtype)
    hd0 = torch.zeros((size, size // 2 + 1), device=dev, dtype=dtype)
    probe_ratios: dict[str, dict[str, float]] = {}
    for probe_tag, probe_rho in (("rho0", 0.0), ("rho1e-7", 1e-7)):
        ops_p = DeconvOperators.build(size=size, sigma_blur=2.0, sigma_noise=0.05, eta_ridge=1e-3, rho_tv=probe_rho, device=dev, dtype=dtype)
        out_p = sampler.sample_chains(ops=ops_p, y=y0, h_data_hat=hd0, n_chains=N_CHAINS, n_iters=N_ITERS, seeds=[301, 302, 303, 304], lam=5e-3)
        fp, _, _, sp_arr = _check_contract_and_samples(out_p, N_CHAINS, N_ITERS, size, f"spectral_{probe_tag}")
        gate_failures.extend(fp)
        if sp_arr is not None:
            ratios = _spectral_band_ratios(sp_arr, ops_p)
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

    mu_hat1 = np.mean(sx1, axis=0) / float(N_ITERS)
    sse_vs_ref = float(np.sum((mu_hat1 - mu_ref) ** 2))

    if gate_failures:
        return 0.0, {
            "reward": 0.0,
            "task": TASK_ID,
            "gate_failures": gate_failures,
            "sse_vs_ref": round(sse_vs_ref, 4),
            "mean_std_lam1": round(std1, 4),
            "mean_std_lam2": round(std2, 4),
            "tv_spec_ratios": {k: round(v, 4) for k, v in tv_spec_ratios.items()},
            "spectral_probes": probe_ratios,
        }

    reward = max(0.0, min(1.0, (SSE_BAD - sse_vs_ref) / (SSE_BAD - SSE_GOOD)))
    return reward, {
        "reward": round(reward, 6),
        "task": TASK_ID,
        "sse_vs_ref": round(sse_vs_ref, 4),
        "mean_std_lam1": round(std1, 4),
        "mean_std_lam2": round(std2, 4),
        "sse_lam2": round(sse_lam2, 4),
        "max_rhat": round(rhat1, 6),
        "tv_spec_ratios": {k: round(v, 4) for k, v in tv_spec_ratios.items()},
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
