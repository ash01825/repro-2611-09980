# Preconditioned Implicit Midpoint Langevin Sampling (arXiv:2611.09980v1)

Independent reproduction and Harbor RL environment for Wang & Lu (2026), *"Preconditioned Implicit Midpoint Langevin Sampling for Non-Smooth Bayesian Imaging"* ([arXiv:2611.09980v1](https://arxiv.org/abs/2611.09980v1)). No official code was released with the paper, so the forward operators, Fourier-ADMM proximal solver, primal-dual certificates, and Langevin baselines were implemented from the paper.

**Reproduction verdict:** **VERIFIED** (Table 4 & Table 10 on Modal L4 GPUs).

## Public Artifacts

- **Harbor RL Environment (Dataset):** [ash01825/neurips26-rl-jp-imla-2611.09980](https://huggingface.co/datasets/ash01825/neurips26-rl-jp-imla-2611.09980)
- **GRPO Post-Trained Model:** [ash01825/qwen2.5-coder-7b-jp-imla-grpo](https://huggingface.co/ash01825/qwen2.5-coder-7b-jp-imla-grpo)
- **Workflow App (`gr.Workflow`):** [Neurips-2026-MLIntern-Repro/neurips26-workflow-jpimla-2611.09980](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-workflow-jpimla-2611.09980)
- **Interactive Explainer:** [ash01825/neurips26-explainer-pimla-2611.09980](https://huggingface.co/spaces/ash01825/neurips26-explainer-pimla-2611.09980)

---

## 1. Claim Reproduction Summary (Modal L4, 48 Chains)

We tested the paper's central claim on $256 \times 256$ TV-regularized Gaussian deconvolution ($\sigma_{\text{blur}}=2.0$, $\sigma=0.05$, $\eta=10^{-3}$, $\rho_{\text{TV}}=0.3$, $\kappa_f \approx 4\times 10^5$): `JP-IMLA` ($N=2{,}000$, $K=12$ ADMM steps, $\rho_a=3$) vs. explicit `SP-MYULA` ($N=2\times 10^5$, $\delta=9.45\times 10^{-3}$) and unpreconditioned `MYULA` ($N=2\times 10^5$, $\delta=3\times 10^{-3}$).

| Phantom | Chains | Paper `JP-IMLA` SSE | Repro `JP-IMLA` SSE | Paper `SP-MYULA` SSE | Repro `SP-MYULA` SSE | Ratio (Paper / Repro) |
|---|---:|---:|---:|---:|---:|---:|
| `geometric` | 8 | 852.72 ± 0.65 | **875.19 ± 0.41** | 3,432.0 ± 1.0 | **3,668.43 ± 1.08** | 4.02× / **4.19×** |
| `shepp_logan` | 4 | 1,012.27 ± 0.63 | **936.70 ± 0.92** | 3,525.6 ± 1.0 | **3,712.69 ± 0.62** | 3.48× / **3.96×** |
| `cameraman` | 4 | 884.52 ± 0.62 | **916.64 ± 0.80** | 3,460.4 ± 2.0 | **3,678.42 ± 0.37** | 3.91× / **4.01×** |

On `geometric`, `SP-MYULA` exhibits the exact Table 10 explicit Euler variance inflation ($\mathrm{tr}(\mathrm{Cov}) = 2.05\times 10^6$, $\langle\hat{\sigma}\rangle = 5.587$ vs. paper $2.05\times 10^6$, $5.591$), while `JP-IMLA` runs in **11.6 s/chain** (`max R̂ = 1.0005`, $\langle\hat{\sigma}\rangle = 1.056$) compared to **1,152.8 s/chain** for `SP-MYULA`. Full diagnostics and discrepancy notes are in [results/summary.md](results/summary.md) and [logs/full_results.json](logs/full_results.json).

---

## 2. Harbor RL Environment & Anti-Hacking Verification

We packaged the paper's core skills into a 10-task [Harbor](https://harborframework.com) suite (`6 train` + `4 held-out` in `harbor_env/tasks/`):

- **Train (`32×32`, fast CPU):** `train-01-gauss-pimla-mh`, `train-02-gauss-pimla-mismatch`, `train-03-tv-prox-admm` (Fourier-ADMM + Prop. 16 primal-dual certificate $U_K$), `train-04-jp-imla-standard`, `train-05-jp-imla-strong-tv`, `train-06-jp-imla-mismatch`.
- **Held-out Eval:** `eval-01-gauss-48-mismatch` ($48\times 48$ anisotropic $M \neq H$), `eval-02-tv-48-unseen` ($48\times 48$ unseen blur/noise/TV), `eval-03-pimla-picard-moreau` (Algorithm 1 Picard `P-IMLA_λ`), and `eval-04-imaging-256-gpu` ($256\times 256$ Modal L4 GPU).

### Why trivial and cheating shortcuts get `0.000`
- Ground-truth test phantoms are generated inside the private verifier (`tests/verify.py`), never placed inside `/app`.
- Every sampler task is checked for determinism, seed sensitivity, draw-moment consistency (`samples` vs `sum_x`/`sum_x2`), stochastic roughness (`draw_tv >= 1.10 * mean_tv`), **dual hidden Gaussian spectral probes** ($\rho_{\mathrm{TV}} = 0$ and $10^{-7}$ with $y=0$ across low/mid/high frequency bands), and **spatial correlation** of pixelwise uncertainty $\hat{\sigma}(i,j)$ against an independent long-chain TV posterior reference (not against ground truth $x^\star$, which would reward MAP).
- Across all 10 tasks (`logs/suite_baselines.json`), `oracle` scores **`1.000`**, while `nop`, `map_deterministic`, `map_plus_noise` (cheating), and `sp_myula` all score **`0.000`**. In an additional red-team audit (`logs/redteam_audit.json`), **`10/10`** non-MCMC shortcut surrogates scored **`0.000`**.

---

## 3. RL Post-Training Results (`Base -> SFT-only -> SFT+GRPO`)

`Qwen/Qwen2.5-Coder-7B-Instruct` scored `0.0000` out of the box due to PyTorch `rfft2`/`Generator` API errors. We applied a calibrated 1-epoch asymmetric cold-start SFT strictly on `train-01..03` (×6) + `train-04` (×8) — leaving `train-05`, `train-06`, and all `eval-*` untouched — followed by 40 steps of GRPO on `train-01..06` on Modal H100 (`~$2.91`). All held-out evaluations use unmodified strict verifiers (`logs/eval_models.json`).

| Held-Out Task | Base 7B `pass@1` | Base 7B `mean@3` | SFT-only 7B `pass@1` | SFT-only 7B `mean@3` | SFT+GRPO 7B `pass@1` | SFT+GRPO 7B `mean@3` | Frontier (`Maritime codex`) `pass@1` | Frontier `mean@3` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `eval-01-gauss-48-mismatch` | 0.0000 | 0.0000 | 1.0000 | 1.0000 | **1.0000** | **1.0000** | 1.0000 | 1.0000 |
| `eval-02-tv-48-unseen` | 0.0000 | 0.0000 | 1.0000 | 0.6667 | **1.0000** | **1.0000** | 0.0000 | 0.6667 |
| `eval-03-pimla-picard-moreau` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | **0.0000** | **0.0000** | 1.0000 | 1.0000 |
| `eval-04-imaging-256-gpu` | 0.0000 | 0.0000 | 0.0000 | 0.0000 | **0.0000** | **0.0000** | 1.0000 | 1.0000 |
| **Macro Average** | **0.0000** | **0.0000** | **0.5000** | **0.4167** | **0.5000** | **0.5000** | **0.7500** | **0.9167** |

GRPO lifted `eval-02-tv-48-unseen` reliability from `0.6667` (`SFT-only`) to **`1.0000`** (`mean@3` `[1.0, 1.0, 1.0]`, beating the Maritime frontier agent's `0.0000 / 0.6667`), while `eval-03` (unseen Picard Moreau algorithm) and `eval-04` ($256\times 256$ CUDA) leave clean headroom.

![GRPO Training Curve](results/figures/grpo_curve.png)

---

## Quickstart

```bash
pip install -r requirements.txt
./run.sh
```

Run the full 48-chain GPU reproduction or Harbor modal canary:

```bash
modal run modal_reproduce.py --mode full
harbor run -p harbor_env/tasks/eval-04-imaging-256-gpu --env modal --agent oracle
```
