"""Deterministic verifier for /app/sampler.py on geometric and cameraman."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import traceback

import numpy as np
import torch

if "/app" not in sys.path:
    sys.path.insert(0, "/app")

from metrics import (
    classical_per_pixel_rhat,
    compute_posterior_spread,
    summarize_per_chain_sse,
)
from operators import DeconvOperators
from phantoms import get_phantom

REWARD_PATH = Path("/logs/verifier/reward.txt")

MODEL_PARAMS = {
    "size": 256,
    "sigma_blur": 2.0,
    "sigma_noise": 0.05,
    "eta_ridge": 1e-3,
    "rho_tv": 0.3,
    "obs_seed": 2026,
}

PHANTOM_SEEDS = {
    "geometric": [11100, 11101, 11102, 11103],
    "cameraman": [13100, 13101, 13102, 13103],
}

N_CHAINS = 4
N_ITERS = 2000

SSE_BAD = 3670.0   # SP-MYULA reference SSE
SSE_GOOD = 900.0   # JP-IMLA target SSE
MIN_SPREAD = 0.6   # Blocks deterministic MAP-denoising shortcuts
MAX_SPREAD = 2.5   # Blocks explicit Euler variance blow-up
MAX_RHAT = 1.05    # Blocks non-mixing chains


def _to_numpy(arr: object) -> np.ndarray:
    if isinstance(arr, torch.Tensor):
        return arr.detach().cpu().to(torch.float64).numpy()
    return np.asarray(arr, dtype=np.float64)


def _write_reward(val: float) -> None:
    REWARD_PATH.parent.mkdir(parents=True, exist_ok=True)
    REWARD_PATH.write_text(f"{val:.6f}\n", encoding="utf-8")


def evaluate() -> tuple[float, dict[str, object]]:
    import sampler

    if not hasattr(sampler, "sample_chains"):
        return 0.0, {"error": "/app/sampler.py does not define sample_chains"}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float64
    size = MODEL_PARAMS["size"]

    phantom_reports: dict[str, dict[str, object]] = {}
    gate_failures: list[str] = []

    for phantom_name, seeds in PHANTOM_SEEDS.items():
        x_star = get_phantom(phantom_name, size)
        ops = DeconvOperators.build(
            size=size,
            sigma_blur=MODEL_PARAMS["sigma_blur"],
            sigma_noise=MODEL_PARAMS["sigma_noise"],
            eta_ridge=MODEL_PARAMS["eta_ridge"],
            rho_tv=MODEL_PARAMS["rho_tv"],
            device=device,
            dtype=dtype,
        )
        _, y, h_data_hat = ops.make_observation(x_star, obs_seed=MODEL_PARAMS["obs_seed"])

        out = sampler.sample_chains(
            ops=ops,
            y=y.clone(),
            h_data_hat=h_data_hat.clone(),
            n_chains=N_CHAINS,
            n_iters=N_ITERS,
            seeds=list(seeds),
        )
        if not isinstance(out, dict):
            gate_failures.append(f"{phantom_name}: return value must be a dict")
            continue
        if "sum_x" not in out or "sum_x2" not in out:
            gate_failures.append(f"{phantom_name}: missing 'sum_x' or 'sum_x2'")
            continue
        if "n_iters" in out and int(out["n_iters"]) != N_ITERS:
            gate_failures.append(
                f"{phantom_name}: n_iters mismatch ({out['n_iters']} != {N_ITERS})"
            )
            continue

        sum_x = _to_numpy(out["sum_x"])
        sum_x2 = _to_numpy(out["sum_x2"])
        expected_shape = (N_CHAINS, size, size)
        if sum_x.shape != expected_shape or sum_x2.shape != expected_shape:
            gate_failures.append(
                f"{phantom_name}: shape mismatch sum_x={sum_x.shape}, sum_x2={sum_x2.shape}"
            )
            continue
        if not (np.all(np.isfinite(sum_x)) and np.all(np.isfinite(sum_x2))):
            gate_failures.append(f"{phantom_name}: non-finite values in chain moments")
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

    if gate_failures or len(phantom_reports) != len(PHANTOM_SEEDS):
        return 0.0, {
            "reward": 0.0,
            "device": device,
            "gate_failures": gate_failures,
            "phantoms": phantom_reports,
        }

    avg_sse = float(
        np.mean([phantom_reports[p]["sse_mean"] for p in PHANTOM_SEEDS])
    )
    reward = max(0.0, min(1.0, (SSE_BAD - avg_sse) / (SSE_BAD - SSE_GOOD)))
    return reward, {
        "reward": round(reward, 6),
        "device": device,
        "avg_sse": round(avg_sse, 4),
        "phantoms": phantom_reports,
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
