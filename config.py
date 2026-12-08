"""Experiment configuration matching Wang & Lu (2026), arXiv:2611.09980v1."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelConfig:
    size: int = 256
    sigma_blur: float = 2.0
    sigma_noise: float = 0.05
    eta_ridge: float = 1e-3  # H = A^T A / sigma_noise^2 + eta_ridge * I -> kappa_f = 4e5
    rho_tv: float = 0.3
    lam: float = 5e-3  # M-norm Moreau smoothing parameter -> kappa_eff^lam = 201
    obs_seed: int = 2026


@dataclass(frozen=True)
class JPIMLAConfig:
    n_iters: int = 2000
    delta: float = 0.141  # 2 / sqrt(201) = 0.141069
    k_admm: int = 12
    rho_a: float = 3.0  # App. B.2


@dataclass(frozen=True)
class SPMYULAConfig:
    n_iters: int = 200_000
    delta: float = 9.45e-3  # App. C.10
    k_admm: int = 50  # Matches Table 10 tr(Cov)=2.05e6, <sigma>=5.591 and ~20ms/iter Blackwell timing
    rho_a: float = 10.0  # tuned for prox^M_{lam g} conditioning; audited in unit tests


@dataclass(frozen=True)
class MYULAConfig:
    n_iters: int = 200_000
    delta: float = 3e-3  # App. C.10
    k_prox: int = 15
    rho_a: float = 200.0  # Euclidean prox_{lam g} has 1/lam = 200


PHANTOM_CHAINS = {
    "geometric": 8,
    "shepp_logan": 4,
    "cameraman": 4,
}

JP_CHECKPOINTS = (10, 20, 50, 100, 200, 500, 1000, 2000)
BASE_CHECKPOINTS = (10, 50, 200, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000)

PAPER_TABLE4 = {
    "geometric": {"ours": (855.22, 0.66), "jp": (852.72, 0.65), "sp_myula": (3432.0, 1.0)},
    "shepp_logan": {"ours": (1013.99, 0.81), "jp": (1012.27, 0.63), "sp_myula": (3525.6, 1.0)},
    "cameraman": {"ours": (890.24, 1.19), "jp": (884.52, 0.62), "sp_myula": (3460.4, 2.0)},
}

PAPER_TABLE10 = {
    "mala_ref": {"tr_cov": 2.67e5, "mean_std": 2.017},
    "p_imla": {"tr_cov": 2.53e5, "mean_std": 1.965, "ratio": 0.95},
    "sp_myula": {"tr_cov": 2.05e6, "mean_std": 5.591, "ratio": 7.68},
}
