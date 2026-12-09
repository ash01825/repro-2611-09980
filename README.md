# repro-2611-09980

Reproduction of Table 4 and Table 10 from Wang & Lu (2026), *"Preconditioned Implicit Midpoint Langevin Sampling for Non-Smooth Bayesian Imaging"* ([arXiv:2611.09980v1](https://arxiv.org/abs/2611.09980v1)), plus a 10-task Harbor RL environment dataset (`6 train` + `4 held-out`) with hardened anti-reward-hacking verification.

## Core Reproduction Files
- `config.py`: Model, sampler, and baseline hyperparameters matching §5, App. B.2, and App. C.10.
- `phantoms.py`: 256×256 `geometric`, `shepp_logan`, and `cameraman` phantoms (standalone reproduction only; never copied into Harbor agent containers).
- `operators.py`: Periodic Gaussian blur, TV forward difference $D$ / $D^\top$, and Fourier-diagonal preconditioners (`"H"`, `"I"`, `"damped"`, custom `M_hat_override`, `m_M`, `L_M`).
- `sampler.py`: `JP-IMLA` (§3, App. B) + Prop. 16 primal-dual certificate.
- `baselines.py`: `SP-MYULA` and `MYULA` with CUDA Graph acceleration.
- `metrics.py`: Per-chain SSE, pooled SSE/PSNR, posterior spread ($\mathrm{tr}(\mathrm{Cov})$, $\langle\hat{\sigma}\rangle$), classical per-pixel $\hat{R}$, and rank-normalized split-$\hat{R}$ / ESS (Vehtari et al., 2021).
- `modal_reproduce.py`: Parallel chain runner on Modal GPUs using `modal.Function.map()`.
- `test_unit.py`: Local unit tests for phantoms, operators, proximal certificates, and diagnostics.
- `logs/`: Reproduction logs, `suite_baselines.json`, and `harbor_canary.log`.
- `results/summary.md`: Paper vs. reproduced comparison tables and verdict.

## Harbor RL Environment Dataset (`harbor_env/`)

### Tasks (`harbor_env/tasks/`)
- **Train split (6 fast CPU tasks, 32×32, `n_chains=4`, `n_iters=250`):**
  - `train-01-gauss-pimla-mh`: Smooth P-IMLA on Gaussian target ($\rho_{\mathrm{TV}}=0$, $M=H$).
  - `train-02-gauss-pimla-mismatch`: Smooth P-IMLA with misspecified $M \neq H$ and optimal $\delta^\star = 2/\sqrt{m_M L_M}$ (Theorem 2).
  - `train-03-tv-prox-admm`: Implement $\mathrm{prox}^M_{\tau(f+g)}$ via Fourier-ADMM + Prop. 16 primal-dual certificate $U_K$.
  - `train-04-jp-imla-standard`: Full `JP-IMLA` TV deconvolution ($32\times 32$, $M=H$, $\rho_{\mathrm{TV}}=0.3$).
  - `train-05-jp-imla-strong-tv`: Full `JP-IMLA` TV deconvolution ($32\times 32$, $M=H$, $\rho_{\mathrm{TV}}=0.8$, heavier blur).
  - `train-06-jp-imla-mismatch`: Full `JP-IMLA` TV deconvolution ($32\times 32$, damped $M \neq H$).
- **Held-out eval split (4 unseen tasks):**
  - `eval-01-gauss-48-mismatch`: $48\times 48$ unseen $M \neq H$ Gaussian target.
  - `eval-02-tv-48-unseen`: $48\times 48$ unseen blur/noise/TV + unseen procedural phantom.
  - `eval-03-pimla-picard-moreau`: $32\times 32$ Algorithm 1 Picard `P-IMLA_λ` with $M$-Moreau envelope.
  - `eval-04-imaging-256-gpu`: Flagship $256\times 256$ L4 GPU task (`shepp_logan` + `cameraman`, `n_iters=2000`).

### Baselines (`harbor_env/baselines/`)
- `nop.py`, `map_deterministic.py`, `map_plus_noise.py` (cheating baseline), `sp_myula.py`, plus `solution/solve.sh` (`oracle`).

### Verification Commands
```bash
# Local unit tests
conda run -n neruips python test_unit.py

# Static Harbor validation (0 findings across all 10 tasks)
conda run -n neruips harbor lint harbor_env/tasks/train-* harbor_env/tasks/eval-*

# Local ($0 Modal) 5-baseline sweep across CPU tasks + eval-04 negative checks
conda run --no-capture-output -n neruips python -u harbor_env/run_local_suite.py --include-gpu-negatives

# Modal canaries (1 CPU task + flagship L4 GPU task)
conda run --no-capture-output -n neruips harbor run -p harbor_env/tasks/train-04-jp-imla-standard --env modal --agent oracle
conda run --no-capture-output -n neruips harbor run -p harbor_env/tasks/eval-04-imaging-256-gpu --env modal --agent oracle
```
