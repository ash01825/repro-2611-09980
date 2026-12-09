"""Convergence diagnostics and reconstruction metrics (Tables 3, 4, 10, 12)."""

import math
import numpy as np
from scipy import stats


def compute_sse(x_mean: np.ndarray, x_star: np.ndarray) -> float:
    diff = x_mean.astype(np.float64) - x_star.astype(np.float64)
    return float(np.sum(diff * diff))


def compute_psnr(x_mean: np.ndarray, x_star: np.ndarray) -> float:
    sse = compute_sse(x_mean, x_star)
    mse = sse / float(x_star.size)
    if mse <= 0.0:
        return float("inf")
    rng = float(np.max(x_star) - np.min(x_star))
    if rng <= 0.0:
        return float("nan")
    return float(10.0 * math.log10((rng * rng) / mse))


def summarize_per_chain_sse(
    chain_means: list[np.ndarray], x_star: np.ndarray
) -> dict[str, object]:
    """Compute per-chain SSE mean ± SE and pooled-mean SSE."""
    sses = [compute_sse(m, x_star) for m in chain_means]
    k = len(sses)
    mean_sse = float(np.mean(sses))
    se_sse = float(np.std(sses, ddof=1) / math.sqrt(k)) if k > 1 else 0.0
    pooled_mean = np.mean(np.stack(chain_means, axis=0), axis=0)
    pooled_sse = compute_sse(pooled_mean, x_star)
    pooled_psnr = compute_psnr(pooled_mean, x_star)
    return {
        "per_chain_sse": sses,
        "sse_mean": mean_sse,
        "sse_se": se_sse,
        "pooled_sse": pooled_sse,
        "pooled_psnr": pooled_psnr,
    }


def compute_posterior_spread(
    chain_sums: list[np.ndarray],
    chain_sum_sqs: list[np.ndarray],
    n_samples: int,
) -> dict[str, float]:
    """Compute pooled tr(Cov) and <sigma_hat> per Appendix C.12 Table 10."""
    k = len(chain_sums)
    total_n = float(k * n_samples)
    ex = np.sum(np.stack(chain_sums, axis=0), axis=0) / total_n
    ex2 = np.sum(np.stack(chain_sum_sqs, axis=0), axis=0) / total_n
    var_pixel = np.maximum(0.0, ex2 - ex * ex)
    tr_cov = float(np.sum(var_pixel))
    mean_std = float(np.mean(np.sqrt(var_pixel)))
    return {"tr_cov": tr_cov, "mean_std": mean_std}


def classical_per_pixel_rhat(
    chain_sums: list[np.ndarray],
    chain_sum_sqs: list[np.ndarray],
    n_samples: int,
) -> dict[str, float]:
    """Classical Gelman-Rubin R-hat per pixel (Gelman & Rubin 1992, Table 3 & Fig 2)."""
    k = len(chain_sums)
    if k < 2 or n_samples < 2:
        return {"max_rhat": float("nan"), "max_abs_rhat_minus_1": float("nan"), "median_rhat": float("nan")}
    means = np.stack(chain_sums, axis=0) / float(n_samples)  # (K, H, W)
    sum_sqs = np.stack(chain_sum_sqs, axis=0)
    # Within-chain unbiased variance s_c^2 = (sum_x2 - n * mean^2) / (n - 1)
    within_vars = np.maximum(0.0, (sum_sqs - float(n_samples) * (means ** 2)) / float(n_samples - 1))
    W = np.mean(within_vars, axis=0)
    grand_mean = np.mean(means, axis=0)
    B_over_n = np.sum((means - grand_mean[None, :, :]) ** 2, axis=0) / float(k - 1)
    var_hat = ((n_samples - 1.0) / float(n_samples)) * W + B_over_n
    valid = W > 1e-18
    rhat = np.ones_like(W)
    rhat[valid] = np.sqrt(var_hat[valid] / W[valid])
    return {
        "max_rhat": float(np.max(rhat)),
        "max_abs_rhat_minus_1": float(np.max(np.abs(rhat - 1.0))),
        "median_rhat": float(np.median(rhat)),
    }


def _rhat_basic(chains_2d: np.ndarray) -> float:
    """Classical R-hat on a (M, N) array of M chains of length N."""
    m, n = chains_2d.shape
    if m < 2 or n < 2:
        return float("nan")
    chain_means = np.mean(chains_2d, axis=1)
    chain_vars = np.var(chains_2d, axis=1, ddof=1)
    W = float(np.mean(chain_vars))
    if W <= 1e-18:
        return 1.0
    B_over_n = float(np.var(chain_means, ddof=1))
    var_hat = ((n - 1.0) / float(n)) * W + B_over_n
    return float(math.sqrt(max(0.0, var_hat / W)))


def _rank_normalize(chains_2d: np.ndarray) -> np.ndarray:
    """Blom inverse-normal rank transformation across all chains pooled."""
    flat = chains_2d.ravel()
    S = flat.size
    ranks = stats.rankdata(flat, method="average")
    u = (ranks - 0.375) / (S + 0.25)
    z = stats.norm.ppf(u)
    return z.reshape(chains_2d.shape)


def _ess_basic(chains_2d: np.ndarray) -> float:
    """Geyer's initial positive sequence bulk ESS across M chains of length N."""
    m, n = chains_2d.shape
    if m < 2 or n < 4:
        return float("nan")
    chain_means = np.mean(chains_2d, axis=1, keepdims=True)
    chain_vars = np.var(chains_2d, axis=1, ddof=1)
    W = float(np.mean(chain_vars))
    if W <= 1e-18:
        return float(m * n)
    B_over_n = float(np.var(chain_means[:, 0], ddof=1))
    var_hat = ((n - 1.0) / float(n)) * W + B_over_n

    # Autocorrelation per chain via FFT
    centered = chains_2d - chain_means
    nfft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(centered, n=nfft, axis=1)
    acf_unnorm = np.fft.irfft(f * np.conj(f), n=nfft, axis=1)[:, :n]
    lags = np.arange(n, 0, -1, dtype=np.float64)[None, :]
    acov = acf_unnorm / lags  # (M, n)
    # Combined autocorrelation rho_t (Vehtari et al. 2021 Eq. 10)
    mean_acov = np.mean(acov, axis=0)
    rho_hat = 1.0 - (W - mean_acov) / var_hat
    rho_hat[0] = 1.0

    # Geyer's initial positive sequence on pairs P_t = rho_{2t} + rho_{2t+1}
    tau_inv_sum = 0.0
    max_pairs = (n - 1) // 2
    prev_p = float("inf")
    for t in range(1, max_pairs):
        p_t = float(rho_hat[2 * t - 1] + rho_hat[2 * t])
        if p_t <= 0.0:
            break
        p_t = min(p_t, prev_p)
        prev_p = p_t
        tau_inv_sum += p_t
    tau = max(1.0, 1.0 + 2.0 * tau_inv_sum)
    return float((m * n) / tau)


def rank_normalized_split_rhat_and_ess(chains: np.ndarray) -> dict[str, float]:
    """Vehtari et al. (2021) rank-normalized split-Rhat and bulk/tail ESS.

    Args:
        chains: shape (K, N) of scalar observable traces across K chains.
    """
    k, n = chains.shape
    half = n // 2
    if k < 2 or half < 4:
        return {"split_rhat": float("nan"), "bulk_ess": float("nan"), "tail_ess": float("nan")}
    # Trim to even length 2*half and split each chain into two halves -> (2K, half)
    trimmed = chains[:, : 2 * half]
    split = np.concatenate([trimmed[:, :half], trimmed[:, half:]], axis=0)

    z_bulk = _rank_normalize(split)
    rhat_bulk = _rhat_basic(z_bulk)

    med = np.median(split)
    z_folded = _rank_normalize(np.abs(split - med))
    rhat_folded = _rhat_basic(z_folded)

    split_rhat = max(rhat_bulk, rhat_folded)
    bulk_ess = _ess_basic(z_bulk)

    # Tail ESS: min of lower 5% and upper 95% indicator ESS
    q05 = np.quantile(split, 0.05)
    q95 = np.quantile(split, 0.95)
    ess_q05 = _ess_basic((split <= q05).astype(np.float64))
    ess_q95 = _ess_basic((split <= q95).astype(np.float64))
    tail_ess = min(ess_q05, ess_q95)

    return {
        "split_rhat": float(split_rhat),
        "bulk_ess": float(bulk_ess),
        "tail_ess": float(tail_ess),
    }
