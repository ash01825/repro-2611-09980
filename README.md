# repro-2611-09980

Reproduction of Table 4 and Table 10 from Wang & Lu (2026), *"Preconditioned Implicit Midpoint Langevin Sampling for Non-Smooth Bayesian Imaging"* ([arXiv:2611.09980v1](https://arxiv.org/abs/2611.09980v1)).

## Files
- `config.py`: Model, sampler, and baseline hyperparameters matching §5, App. B.2, and App. C.10.
- `phantoms.py`: 256×256 `geometric`, `shepp_logan`, and `cameraman` phantoms.
- `operators.py`: Periodic Gaussian blur, TV forward difference $D$ / $D^\top$, and Fourier-diagonal preconditioner $M = H$.
- `sampler.py`: `JP-IMLA` (§3, App. B, $K=12$ ADMM steps, $\rho_a=3$, $\delta=0.141$, $N=2{,}000$) + primal-dual certificate.
- `baselines.py`: `SP-MYULA` ($\delta=9.45\times 10^{-3}$, $K_{\mathrm{ADMM}}=50$, $N=2\times 10^5$) and `MYULA` ($\delta=3\times 10^{-3}$, $N=2\times 10^5$) with CUDA Graph acceleration.
- `metrics.py`: Per-chain SSE, pooled SSE/PSNR, posterior spread ($\mathrm{tr}(\mathrm{Cov})$, $\langle\hat{\sigma}\rangle$), classical per-pixel $\hat{R}$, and rank-normalized split-$\hat{R}$ / ESS (Vehtari et al., 2021).
- `modal_reproduce.py`: Parallel chain runner on Modal GPUs using `modal.Function.map()`.
- `test_unit.py`: Local unit tests for phantoms, operators, proximal certificates, and diagnostics.
- `logs/`: Raw JSON outputs from smoke test and full 3-phantom runs.
- `results/summary.md`: Paper vs. reproduced comparison tables and verdict.

## Usage
```bash
# Local unit tests
conda run -n neruips python test_unit.py

# Step 1: 1-chain Modal smoke test + cost estimate
conda run --no-capture-output -n neruips modal run modal_reproduce.py --mode smoke

# Step 2: Full 3-phantom parallel Modal run (16 chains x 3 methods = 48 chains)
conda run --no-capture-output -n neruips modal run modal_reproduce.py --mode full
```

## Harbor RL Environment (`harbor_env/tasks/jp-imla-2611-09980/`)
Packaged as a Harbor GPU task with a separate verifier container (`verifier.environment_mode = "separate"`), continuous SSE-scaled reward in `[0.0, 1.0]`, and strict `0.0` gating on posterior spread (`0.6 <= <sigma_hat> <= 2.5`) and multi-chain mixing (`max R_hat <= 1.05`):

```bash
# Static task validation
conda run -n neruips harbor lint harbor_env/tasks/jp-imla-2611-09980

# Oracle canary on Modal L4 GPU (expected reward ≈ 1.0)
conda run --no-capture-output -n neruips harbor run -p harbor_env/tasks/jp-imla-2611-09980 --env modal --agent oracle

# Negative check with unimplemented stub (expected reward = 0.0)
conda run --no-capture-output -n neruips harbor run -p harbor_env/tasks/jp-imla-2611-09980 --env modal --agent nop
```

Verified canary and negative check logs are recorded in `logs/harbor_canary.log`.

