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
from skimage import data, transform
from metrics import summarize_per_chain_sse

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
