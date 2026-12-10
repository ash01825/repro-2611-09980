"""GRPO post-training and held-out evaluation on Modal for Harbor 2611.09980 tasks.

Usage:
  conda run --no-capture-output -n neruips modal run modal_grpo.py --mode preflight
  conda run --no-capture-output -n neruips modal run modal_grpo.py --mode train
  conda run --no-capture-output -n neruips modal run modal_grpo.py --mode eval
  conda run --no-capture-output -n neruips modal run modal_grpo.py --mode frontier32b
"""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

import modal

APP_NAME = "repro-2611-09980-grpo"
VOL_NAME = "repro-2611-09980-grpo-vol"
BASE_MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"
FRONTIER_32B_MODEL_ID = "Qwen/Qwen2.5-Coder-32B-Instruct"

A100_80GB_USD_PER_HR = 2.50
H100_USD_PER_HR = 3.95
L4_USD_PER_HR = 0.80

TRAIN_TASKS = [
    "train-01-gauss-pimla-mh",
    "train-02-gauss-pimla-mismatch",
    "train-03-tv-prox-admm",
    "train-04-jp-imla-standard",
    "train-05-jp-imla-strong-tv",
    "train-06-jp-imla-mismatch",
]

EVAL_TASKS = [
    "eval-01-gauss-48-mismatch",
    "eval-02-tv-48-unseen",
    "eval-03-pimla-picard-moreau",
    "eval-04-imaging-256-gpu",
]

vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

rl_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "trl[vllm,peft]==1.20.0",
        "datasets>=3.0.0",
        "numpy",
        "scipy",
        "scikit-image",
    )
    .env(
        {
            "HF_HOME": "/vol/hf_cache",
            "HF_HUB_CACHE": "/vol/hf_cache/hub",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir("harbor_env/tasks", remote_path="/root/harbor_env/tasks")
)

l4_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "numpy", "scipy", "scikit-image")
    .add_local_dir(
        "harbor_env/tasks/eval-04-imaging-256-gpu",
        remote_path="/root/eval04",
    )
)

app = modal.App(APP_NAME)

REMOTE_TASKS_ROOT = Path("/root/harbor_env/tasks")

SYSTEM_PROMPT = (
    "You are an expert scientific computing and Bayesian MCMC engineer. "
    "Implement `/app/sampler.py` completely and accurately in a single ```python ... ``` code block. "
    "Do not leave placeholders, stubs, or `NotImplementedError`. "
    "Keep all code self-contained using `torch`, `numpy`, `math`, Python standard library, "
    "and `from operators import DeconvOperators`. "
    "Ensure strict per-chain determinism using `torch.Generator(device=ops.device).manual_seed(seed)` "
    "and cold start X_0 = 0."
)

# Concise domain equations/API hints (API attribute/shape notes and math equations only; no Python code lines)
CONCISE_MATH_HINTS = """
### API & Shape Notes (`operators.py`)
- Scalar fields `ops.m_M`, `ops.L_M`, `ops.rho_tv`, `ops.sigma_noise`, `ops.eta_ridge` are Python `float`s (`ops.size` is `int`). Use `math` functions on Python scalars, not tensor ops.
- Spectral fields `ops.A_hat`, `ops.H_hat`, `ops.M_hat`, `ops.M_inv_sqrt_hat`, `ops.dtd_hat`, and `h_data_hat` are real 2D Fourier (`rfft2`) tensors of shape `(n, n // 2 + 1)`. Transform spatial tensors to frequency space with 2D real FFT before elementwise multiplication (never matrix multiplication), and transform back to spatial `(..., n, n)` with explicit output shape `(n, n)`. `DeconvOperators` exposes `M_hat` and `M_inv_sqrt_hat` (no `M_inv_hat` attribute).
- `ops.grad_D` maps `(..., n, n)` to `(..., 2, n, n)`; `ops.div_DT` maps `(..., 2, n, n)` to `(..., n, n)` and is the exact adjoint $+D^\\top$.
- `ops.f_val` and `ops.tv_val` return Python `float`s (no autograd).
- Seed each chain deterministically with a per-chain PyTorch generator for Gaussian noise draws (initialization tensors do not accept a generator).
- Thinned draws `"samples"` of shape `(n_chains, 16, n, n)` must come from 16 evenly spaced 1-based iterations across `[n_iters // 2 + 1, n_iters]`.

### Mathematical Reference (Wang & Lu, 2026)
- Smooth P-IMLA (Eq. 9 & Theorem 2, $\\rho_{\\mathrm{TV}} = 0$):
  $\\delta = 2 / \\sqrt{m_M L_M}$, $\\tau = \\delta / 2$, $w_n = X_n + \\sqrt{\\tau}\\,M^{-1/2}\\xi_n$,
  $\\hat{p}_n = (\\tau \\hat{h}_{\\mathrm{data}} + \\hat{M}\\hat{w}_n) / (\\tau \\hat{H} + \\hat{M})$, $X_{n+1} = 2 p_n - X_n$.
- Non-smooth TV prox $\\mathrm{prox}^M_{\\tau(f+g)}(w)$ via 2-block Fourier-ADMM (penalty $\\rho_a > 0$, threshold $\\rho_{\\mathrm{TV}}/\\rho_a$):
  $x$-step: $(\\hat{H} + \\tau^{-1}\\hat{M} + \\rho_a \\widehat{D^\\top D})^{-1}(\\hat{h}_{\\mathrm{data}} + \\tau^{-1}\\hat{M}\\hat{w} + \\rho_a \\widehat{D^\\top(z - u)})$;
  $z$-step: elementwise soft-threshold of $Dx + u$ by $\\rho_{\\mathrm{TV}}/\\rho_a$;
  $u$-step: $u + (Dx - z)$.
- Prop. 16 certificate $U_K$: $y_K = \\mathrm{clip}(\\rho_a u_K, -\\rho_{\\mathrm{TV}}, \\rho_{\\mathrm{TV}})$, $a_K = H x_K - h_{\\mathrm{data}} + \\tau^{-1} M(x_K - w) + D^\\top y_K$,
  $c_K = \\rho_{\\mathrm{TV}}\\|Dx_K\\|_1 - \\langle y_K, Dx_K\\rangle$, $\\mu_{\\mathrm{prox}} = m_M + \\tau^{-1}$, $U_K = \\max(0, c_K + \\|a_K\\|_{M^{-1}}^2 / (2\\mu_{\\mathrm{prox}}))$.
- JP-IMLA ($\\rho_{\\mathrm{TV}} > 0$): always compute $\\delta$ and $\\tau = \\delta / 2$ inside `sample_chains`, branching cleanly on $\\rho_{\\mathrm{TV}} = 0$ vs $\\rho_{\\mathrm{TV}} > 0$. For $\\rho_{\\mathrm{TV}} > 0$, use Moreau-calibrated $\\delta = 2 / \\sqrt{m_M (L_M + 1/\\lambda)}$ with $\\lambda = 5\\times 10^{-3}$, batched warm-started inner ADMM over `(n_chains, n, n)` with dual variables of shape `(n_chains, 2, n, n)`, penalty $\\rho_a = 5\\,\\rho_{\\mathrm{TV}}$, and reflection $X_{n+1} = 2 p_n - X_n$.
""".strip()


OPERATORS_API_SUMMARY = """
```python
class DeconvOperators:
    size: int                 # Grid dimension n (images are (n, n))
    sigma_blur: float
    sigma_noise: float
    eta_ridge: float
    rho_tv: float
    device: torch.device
    dtype: torch.dtype
    A_hat: torch.Tensor       # real rfft2 tensor, shape (n, n//2 + 1)
    H_hat: torch.Tensor       # real rfft2 tensor, shape (n, n//2 + 1), eigenvalues of H = A^T A / sigma^2 + eta I
    M_hat: torch.Tensor       # real rfft2 tensor, shape (n, n//2 + 1), preconditioner M
    M_inv_sqrt_hat: torch.Tensor  # real rfft2 tensor, shape (n, n//2 + 1), M^{-1/2}
    dtd_hat: torch.Tensor     # real rfft2 tensor, shape (n, n//2 + 1), eigenvalues of D^T D

    @property
    def m_M(self) -> float: ...   # min_k (H_hat / M_hat) as Python float
    @property
    def L_M(self) -> float: ...   # max_k (H_hat / M_hat) as Python float

    def apply_A(self, x: torch.Tensor) -> torch.Tensor: ...
    def apply_H(self, x: torch.Tensor) -> torch.Tensor: ...
    def apply_M(self, x: torch.Tensor) -> torch.Tensor: ...
    def apply_M_inv(self, x: torch.Tensor) -> torch.Tensor: ...
    def apply_M_inv_sqrt(self, xi: torch.Tensor) -> torch.Tensor: ...

    @staticmethod
    def grad_D(x: torch.Tensor) -> torch.Tensor: ...   # (..., n, n) -> (..., 2, n, n)
    @staticmethod
    def div_DT(p: torch.Tensor) -> torch.Tensor: ...   # (..., 2, n, n) -> (..., n, n), adjoint +D^T

    def f_val(self, x: torch.Tensor, y: torch.Tensor) -> float: ...
    def tv_val(self, x: torch.Tensor) -> float: ...
    def m_norm_sq(self, v: torch.Tensor) -> float: ...
    def m_inv_norm_sq(self, v: torch.Tensor) -> float: ...
```
""".strip()


def build_task_messages(
    task_slug: str,
    tasks_root: Path = REMOTE_TASKS_ROOT,
    include_hints: bool = False,
) -> list[dict[str, str]]:
    task_dir = tasks_root.resolve() / task_slug
    instruction = (task_dir / "instruction.md").read_text(encoding="utf-8")
    stub = (task_dir / "environment" / "sampler.py").read_text(encoding="utf-8")

    parts = [
        f"## Task: {task_slug}\n\n{instruction}",
        f"## `/app/operators.py` API (`from operators import DeconvOperators`)\n{OPERATORS_API_SUMMARY}",
        f"## `/app/sampler.py` stub to implement completely\n```python\n{stub}\n```",
    ]
    if include_hints:
        parts.append(CONCISE_MATH_HINTS)
    parts.append(
        "Output ONLY the complete implementation of `/app/sampler.py` inside a single ```python ... ``` code block."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def extract_python_code(text: str) -> str:
    """Extract Python code for sampler.py from a model completion."""
    if not text:
        return ""
    fences = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fences:
        valid = []
        for block in fences:
            try:
                ast.parse(block)
                valid.append(block.strip())
            except SyntaxError:
                pass
        if valid:
            return valid[-1]
        return max(fences, key=len).strip()

    stripped = text.strip()
    for marker in ("from ", "import ", '"""', "def "):
        idx = stripped.find(marker)
        if idx != -1:
            candidate = stripped[idx:]
            try:
                ast.parse(candidate)
                return candidate
            except SyntaxError:
                pass
    return stripped


def _completion_to_text(completion: object) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        texts = []
        for msg in completion:
            if isinstance(msg, dict):
                texts.append(str(msg.get("content", "")))
            else:
                texts.append(str(msg))
        return "\n".join(texts)
    return str(completion)


def score_single_cpu_task(
    task_slug: str,
    code: str,
    tasks_root: Path = REMOTE_TASKS_ROOT,
    timeout_sec: int = 10,
) -> dict[str, object]:
    """Score one generated sampler.py in an isolated subprocess with torch.set_num_threads(1)."""
    if not code.strip():
        return {"reward": 0.0, "error": "empty_code"}
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return {"reward": 0.0, "error": f"syntax_error: {exc}"}

    task_dir = tasks_root.resolve() / task_slug
    env_dir = task_dir / "environment"
    verify_py = task_dir / "tests" / "verify.py"

    with tempfile.TemporaryDirectory(prefix=f"score_{task_slug}_") as tmp:
        tmp_path = Path(tmp)
        app_dir = tmp_path / "app"
        app_dir.mkdir(parents=True, exist_ok=True)
        reward_path = tmp_path / "reward.txt"

        for fname in ("operators.py", "metrics.py"):
            shutil.copy2(env_dir / fname, app_dir / fname)
        (app_dir / "sampler.py").write_text(code, encoding="utf-8")

        env = os.environ.copy()
        env["HARBOR_APP_DIR"] = str(app_dir)
        env["HARBOR_REWARD_PATH"] = str(reward_path)
        env["PYTHONPATH"] = str(app_dir)
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"

        runner = (
            "import runpy, sys, torch; "
            "torch.set_num_threads(1); "
            "runpy.run_path(sys.argv[1], run_name='__main__')"
        )
        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, "-c", runner, str(verify_py)],
                cwd=str(app_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return {"reward": 0.0, "error": f"timeout_{timeout_sec}s", "elapsed_sec": float(timeout_sec)}
        elapsed = time.perf_counter() - t0

        reward = 0.0
        if reward_path.exists():
            try:
                reward = float(reward_path.read_text(encoding="utf-8").strip())
            except ValueError:
                reward = 0.0
        if not math.isfinite(reward):
            reward = 0.0
        reward = max(0.0, min(1.0, reward))

        report = {}
        try:
            report = json.loads(proc.stdout)
        except Exception:
            report = {
                "raw_stdout": proc.stdout[-400:],
                "raw_stderr": proc.stderr[-400:],
                "returncode": proc.returncode,
            }
        return {
            "reward": reward,
            "elapsed_sec": round(elapsed, 3),
            "report": report,
        }


_SHAPED_SUBPROCESS_SCRIPT = r'''
import json, math, os, runpy, sys, traceback
from pathlib import Path
import numpy as np
import torch

torch.set_num_threads(1)

task_slug = sys.argv[1]
verify_py = sys.argv[2]
app_dir = os.environ["HARBOR_APP_DIR"]
reward_path = Path(os.environ["HARBOR_REWARD_PATH"])
if app_dir not in sys.path:
    sys.path.insert(0, app_dir)

# 1. Run exact verify.py first for strict score
strict_reward = 0.0
verify_report = {}
try:
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        runpy.run_path(verify_py, run_name="__main__")
    if reward_path.exists():
        strict_reward = float(reward_path.read_text(encoding="utf-8").strip())
    if buf.getvalue().strip():
        verify_report = json.loads(buf.getvalue())
except SystemExit:
    if reward_path.exists():
        try:
            strict_reward = float(reward_path.read_text(encoding="utf-8").strip())
        except Exception:
            pass
    try:
        if buf.getvalue().strip():
            verify_report = json.loads(buf.getvalue())
    except Exception:
        pass
except Exception as exc:
    verify_report = {"error": f"{type(exc).__name__}: {exc}"}

if not math.isfinite(strict_reward):
    strict_reward = 0.0
strict_reward = max(0.0, min(1.0, strict_reward))

# 2. Compute training-only shaped components (total <= 1.0)
shaped = 0.0
comp = {"shape_ok": 0.0, "probe_rho0": 0.0, "probe_rho1e7": 0.0, "strict": round(strict_reward, 6)}

is_tv_task = task_slug in (
    "train-04-jp-imla-standard",
    "train-05-jp-imla-strong-tv",
    "train-06-jp-imla-mismatch",
)

def _has_spectral_probes(rep):
    return isinstance(rep, dict) and isinstance(rep.get("spectral_probes"), dict)

def _probe_band_ok_from_report(rep, tag):
    probes = rep.get("spectral_probes") or {}
    gfs = rep.get("gate_failures") or []
    if any(str(gf).startswith(f"spectral_{tag}:") for gf in gfs):
        return False
    rp = probes.get(tag)
    if not isinstance(rp, dict):
        return False
    for b in ("low", "mid", "high"):
        if b not in rp:
            return False
        val = float(rp[b])
        if not math.isfinite(val) or val < 0.50 or val > 1.90:
            return False
    return True

def _dense_tv_shaping(rep):
    ms = rep.get("mean_std")
    rms = rep.get("ref_mean_std")
    c3 = rep.get("corr_3x3")
    rh = rep.get("max_rhat")
    sse = rep.get("sse_vs_ref")

    s_std = 0.0
    if ms is not None and rms is not None:
        ms, rms = float(ms), float(rms)
        if math.isfinite(ms) and math.isfinite(rms) and ms > 0.0 and rms > 0.0:
            s_std = 0.15 * min(ms / rms, rms / ms)

    s_corr = 0.0
    if c3 is not None:
        c3 = float(c3)
        if math.isfinite(c3):
            s_corr = 0.10 * max(0.0, min(1.0, c3))

    s_rhat = 0.0
    if rh is not None:
        rh = float(rh)
        if math.isfinite(rh) and rh >= 0.9:
            if rh <= 1.05:
                s_rhat = 0.05
            else:
                s_rhat = 0.05 * math.exp(-5.0 * (rh - 1.05))

    s_sse = 0.0
    if sse is not None:
        sse = float(sse)
        if math.isfinite(sse) and sse >= 0.0:
            s_sse = 0.10 * (0.5 / (1.0 + sse / 40.0) + 0.5 / (1.0 + sse / 500.0))

    total = s_std + s_corr + s_rhat + s_sse
    return total, {
        "std": round(s_std, 6),
        "corr_3x3": round(s_corr, 6),
        "rhat": round(s_rhat, 6),
        "sse": round(s_sse, 6),
    }

if is_tv_task and _has_spectral_probes(verify_report):
    # Skip duplicate o0/o1 probe re-runs when verify_report already has spectral_probes
    comp["shape_ok"] = 0.10
    shaped += 0.10
    if _probe_band_ok_from_report(verify_report, "rho0"):
        comp["probe_rho0"] = 0.10
        shaped += 0.10
    if _probe_band_ok_from_report(verify_report, "rho1e-7"):
        comp["probe_rho1e7"] = 0.10
        shaped += 0.10
    dense_tv, tv_terms = _dense_tv_shaping(verify_report)
    comp["dense_tv"] = round(dense_tv, 6)
    comp["tv_terms"] = tv_terms
    shaped += dense_tv
    if strict_reward > 0.0:
        shaped += 0.30 * strict_reward
elif strict_reward > 0.0:
    comp = {"shape_ok": 0.15, "probe_rho0": 0.25, "probe_rho1e7": 0.30, "strict": round(strict_reward, 6)}
    shaped = 0.70 + 0.30 * strict_reward
else:
  try:
    with contextlib.redirect_stdout(io.StringIO()):
        import sampler
        from operators import DeconvOperators

    if task_slug == "train-03-tv-prox-admm":
        if hasattr(sampler, "compute_jp_certificate") and hasattr(sampler, "solve_tv_prox"):
            ops = DeconvOperators.build(size=32, sigma_blur=2.0, sigma_noise=0.05, eta_ridge=1e-3, rho_tv=0.3, device="cpu", dtype=torch.float64)
            x_star = torch.zeros((32, 32), dtype=torch.float64)
            x_star[8:24, 8:24] = 0.8
            _, _, hd = ops.make_observation(x_star.numpy(), obs_seed=5103)
            w = x_star.clone()
            res = sampler.solve_tv_prox(ops, w.clone(), hd.clone(), tau=0.07, k_admm=20, rho_a=3.0)
            if isinstance(res, dict) and all(k in res for k in ("x", "z", "u", "U_k")):
                xk = torch.as_tensor(res["x"], dtype=torch.float64)
                zk = torch.as_tensor(res["z"], dtype=torch.float64)
                uk = torch.as_tensor(res["u"], dtype=torch.float64)
                if xk.shape == (32, 32) and zk.shape == (2, 32, 32) and uk.shape == (2, 32, 32) and torch.all(torch.isfinite(xk)):
                    comp["shape_ok"] = 0.15
                    shaped += 0.15
                    # Certificate accuracy check
                    y_k = torch.clamp(3.0 * uk, -ops.rho_tv, ops.rho_tv)
                    dx_k = ops.grad_D(xk)
                    h_data = torch.fft.irfft2(hd, s=(32, 32))
                    a_k = ops.apply_H(xk) - h_data + (1.0 / 0.07) * ops.apply_M(xk - w) + ops.div_DT(y_k)
                    c_k = float(ops.rho_tv * torch.sum(torch.abs(dx_k)) - torch.sum(y_k * dx_k))
                    mu_p = ops.m_M + 1.0 / 0.07
                    u_true = max(0.0, c_k + ops.m_inv_norm_sq(a_k) / (2.0 * mu_p))
                    u_got = float(res["U_k"])
                    if math.isfinite(u_got) and abs(u_got - u_true) / max(u_true, 1e-12) < 1e-4:
                        comp["probe_rho0"] = 0.25
                        shaped += 0.25
                    res50 = sampler.solve_tv_prox(ops, w.clone(), hd.clone(), tau=0.07, k_admm=50, rho_a=3.0)
                    res5 = sampler.solve_tv_prox(ops, w.clone(), hd.clone(), tau=0.07, k_admm=5, rho_a=3.0)
                    if float(res50["U_k"]) < 0.25 * max(float(res5["U_k"]), 1e-12):
                        comp["probe_rho1e7"] = 0.30
                        shaped += 0.30
        shaped += 0.30 * strict_reward
    else:
        task_cfg = {
            "train-01-gauss-pimla-mh": (2.0, 0.0, "H", None),
            "train-02-gauss-pimla-mismatch": (2.0, 0.0, "damped", 0.015),
            "train-04-jp-imla-standard": (2.0, 0.3, "H", None),
            "train-05-jp-imla-strong-tv": (2.8, 0.8, "H", None),
            "train-06-jp-imla-mismatch": (2.0, 0.3, "damped", 0.02),
        }[task_slug]
        sb, rtv, prec, em = task_cfg
        w_shape = 0.10 if rtv > 0.0 else 0.15
        w_p0 = 0.10 if rtv > 0.0 else 0.25
        w_p1 = 0.10 if rtv > 0.0 else 0.30

        def _valid_out(o, nc, ni, sz):
            if not isinstance(o, dict):
                return False
            for k in ("sum_x", "sum_x2", "samples", "n_iters"):
                if k not in o:
                    return False
            sx = np.asarray(o["sum_x"], dtype=np.float64)
            sx2 = np.asarray(o["sum_x2"], dtype=np.float64)
            sp = np.asarray(o["samples"], dtype=np.float64)
            if sx.shape != (nc, sz, sz) or sx2.shape != (nc, sz, sz) or sp.shape != (nc, 16, sz, sz):
                return False
            if not (np.all(np.isfinite(sx)) and np.all(np.isfinite(sx2)) and np.all(np.isfinite(sp))):
                return False
            if nc >= 2 and float(np.mean(np.abs(sx[0] - sx[1]))) / float(ni) < 1e-6:
                return False
            return True

        def _band_ok(sp, ops_p):
            n = ops_p.size
            flat = sp.reshape(-1, n, n)
            sh = np.fft.rfft2(flat)
            emp = np.mean(sh.real ** 2 + sh.imag ** 2, axis=0) / float(n * n)
            tgt = 1.0 / ops_p.H_hat.detach().cpu().numpy()
            ky = np.fft.fftfreq(n) * n
            kx = np.fft.rfftfreq(n) * n
            kr = np.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2)
            for m in ((kr > 0) & (kr <= n / 8.0), (kr > n / 8.0) & (kr <= n / 4.0), kr > n / 4.0):
                ratio = float(np.mean(emp[m]) / np.mean(tgt[m]))
                if not math.isfinite(ratio) or ratio < 0.50 or ratio > 1.90:
                    return False
            return True

        if hasattr(sampler, "sample_chains"):
            ops_main = DeconvOperators.build(size=32, sigma_blur=sb, sigma_noise=0.05, eta_ridge=1e-3, rho_tv=rtv, device="cpu", dtype=torch.float64, preconditioner=prec, eta_M=em)
            y0 = torch.zeros((32, 32), dtype=torch.float64)
            hd0 = torch.zeros((32, 17), dtype=torch.float64)
            o_shape = sampler.sample_chains(ops=ops_main, y=y0.clone(), h_data_hat=hd0.clone(), n_chains=2, n_iters=32, seeds=[101, 102])
            if _valid_out(o_shape, 2, 32, 32):
                comp["shape_ok"] = w_shape
                shaped += w_shape

                # Probe rho=0
                ops0 = DeconvOperators.build(size=32, sigma_blur=sb, sigma_noise=0.05, eta_ridge=1e-3, rho_tv=0.0, device="cpu", dtype=torch.float64, preconditioner=prec, eta_M=em)
                o0 = sampler.sample_chains(ops=ops0, y=y0.clone(), h_data_hat=hd0.clone(), n_chains=4, n_iters=120, seeds=[301, 302, 303, 304])
                if _valid_out(o0, 4, 120, 32) and _band_ok(np.asarray(o0["samples"], dtype=np.float64), ops0):
                    comp["probe_rho0"] = w_p0
                    shaped += w_p0

                # Probe rho=1e-7
                ops1 = DeconvOperators.build(size=32, sigma_blur=sb, sigma_noise=0.05, eta_ridge=1e-3, rho_tv=1e-7, device="cpu", dtype=torch.float64, preconditioner=prec, eta_M=em)
                o1 = sampler.sample_chains(ops=ops1, y=y0.clone(), h_data_hat=hd0.clone(), n_chains=4, n_iters=120, seeds=[301, 302, 303, 304])
                if _valid_out(o1, 4, 120, 32) and _band_ok(np.asarray(o1["samples"], dtype=np.float64), ops1):
                    comp["probe_rho1e7"] = w_p1
                    shaped += w_p1

        if strict_reward > 0.0:
            shaped += 0.30 * strict_reward
  except Exception as exc:
    comp["exception"] = f"{type(exc).__name__}: {exc}"

print(json.dumps({
    "shaped_reward": round(max(0.0, min(1.0, shaped)), 6),
    "strict_reward": round(strict_reward, 6),
    "components": comp,
    "verify_report": verify_report,
}))
'''


def score_single_train_shaped(
    task_slug: str,
    code: str,
    tasks_root: Path = REMOTE_TASKS_ROOT,
    timeout_sec: int = 25,
) -> dict[str, object]:
    """Training-only shaped scorer on train-01..06 in isolated subprocess (torch.set_num_threads(1), 25s timeout)."""
    if task_slug not in TRAIN_TASKS:
        raise ValueError(f"Shaped scorer is strictly for train tasks, got {task_slug!r}")
    if not code.strip():
        return {"reward": 0.0, "strict_reward": 0.0, "error": "empty_code"}
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return {"reward": 0.0, "strict_reward": 0.0, "error": f"syntax_error: {exc}"}

    task_dir = tasks_root.resolve() / task_slug
    env_dir = task_dir / "environment"
    verify_py = task_dir / "tests" / "verify.py"

    with tempfile.TemporaryDirectory(prefix=f"train_shaped_{task_slug}_") as tmp:
        tmp_path = Path(tmp)
        app_dir = tmp_path / "app"
        app_dir.mkdir(parents=True, exist_ok=True)
        reward_path = tmp_path / "reward.txt"
        helper_py = tmp_path / "_shaped_eval.py"

        for fname in ("operators.py", "metrics.py"):
            shutil.copy2(env_dir / fname, app_dir / fname)
        (app_dir / "sampler.py").write_text(code, encoding="utf-8")
        helper_py.write_text(_SHAPED_SUBPROCESS_SCRIPT, encoding="utf-8")

        env = os.environ.copy()
        env["HARBOR_APP_DIR"] = str(app_dir)
        env["HARBOR_REWARD_PATH"] = str(reward_path)
        env["PYTHONPATH"] = str(app_dir)
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, str(helper_py), task_slug, str(verify_py)],
                cwd=str(app_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return {"reward": 0.0, "strict_reward": 0.0, "error": f"timeout_{timeout_sec}s", "elapsed_sec": float(timeout_sec)}
        elapsed = time.perf_counter() - t0

        try:
            parsed = json.loads(proc.stdout.strip().splitlines()[-1])
            return {
                "reward": float(parsed.get("shaped_reward", 0.0)),
                "strict_reward": float(parsed.get("strict_reward", 0.0)),
                "components": parsed.get("components", {}),
                "report": parsed.get("verify_report", {}),
                "elapsed_sec": round(elapsed, 3),
            }
        except Exception:
            return {
                "reward": 0.0,
                "strict_reward": 0.0,
                "elapsed_sec": round(elapsed, 3),
                "error": proc.stderr[-300:] if proc.stderr else f"rc={proc.returncode}",
            }


def score_train_batch_parallel(
    task_slugs: list[str],
    codes: list[str],
    timeout_sec: int = 25,
) -> list[dict[str, object]]:
    """Score train rollouts in parallel via isolated local subprocesses (never touches eval-*)."""
    for slug in task_slugs:
        if slug not in TRAIN_TASKS:
            raise ValueError(f"Refusing to score non-train task {slug!r} during training!")
    max_workers = min(len(codes), max(4, os.cpu_count() or 8), 16)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(
            pool.map(
                lambda pair: score_single_train_shaped(pair[0], pair[1], REMOTE_TASKS_ROOT, timeout_sec),
                zip(task_slugs, codes),
            )
        )
    return results


@app.function(image=l4_image, gpu="L4", timeout=900)
def score_eval04_l4(code: str) -> dict[str, object]:
    """Run eval-04-imaging-256-gpu verifier on a Modal L4 GPU."""
    if not code.strip():
        return {"reward": 0.0, "error": "empty_code"}
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return {"reward": 0.0, "error": f"syntax_error: {exc}"}

    eval_root = Path("/root/eval04")
    verify_py = eval_root / "tests" / "verify.py"
    with tempfile.TemporaryDirectory(prefix="eval04_l4_") as tmp:
        tmp_path = Path(tmp)
        app_dir = tmp_path / "app"
        app_dir.mkdir(parents=True, exist_ok=True)
        reward_path = tmp_path / "reward.txt"

        for fname in ("operators.py", "metrics.py"):
            shutil.copy2(eval_root / "environment" / fname, app_dir / fname)
        (app_dir / "sampler.py").write_text(code, encoding="utf-8")

        env = os.environ.copy()
        env["HARBOR_APP_DIR"] = str(app_dir)
        env["HARBOR_REWARD_PATH"] = str(reward_path)
        env["PYTHONPATH"] = str(app_dir)

        t0 = time.perf_counter()
        try:
            proc = subprocess.run(
                [sys.executable, str(verify_py)],
                cwd=str(app_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=600,
            )
        except subprocess.TimeoutExpired:
            return {"reward": 0.0, "error": "timeout_600s", "elapsed_sec": 600.0}
        elapsed = time.perf_counter() - t0

        reward = 0.0
        if reward_path.exists():
            try:
                reward = float(reward_path.read_text(encoding="utf-8").strip())
            except ValueError:
                reward = 0.0
        reward = max(0.0, min(1.0, reward)) if math.isfinite(reward) else 0.0

        try:
            report = json.loads(proc.stdout)
        except Exception:
            report = {
                "raw_stdout": proc.stdout[-500:],
                "raw_stderr": proc.stderr[-500:],
                "returncode": proc.returncode,
            }
        return {"reward": reward, "elapsed_sec": round(elapsed, 3), "report": report}


def _generate_vllm_batch(
    llm,
    tokenizer,
    prompts_messages: list[list[dict[str, str]]],
    n: int,
    temperature: float,
    max_tokens: int = 2048,
    seed: int = 42,
) -> list[list[str]]:
    from vllm import SamplingParams

    formatted = [
        tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        for m in prompts_messages
    ]
    sp = SamplingParams(
        n=n,
        temperature=temperature,
        top_p=0.95 if temperature > 0.0 else 1.0,
        max_tokens=max_tokens,
        seed=seed,
    )
    outputs = llm.generate(formatted, sp)
    return [[cand.text for cand in out.outputs] for out in outputs]


@app.function(
    image=rl_image,
    gpu="A100-80GB",
    volumes={"/vol": vol},
    timeout=7200,
)
def run_preflight_remote(
    include_hints: bool = False,
    from_sft_dir: bool = False,
) -> dict[str, object]:
    """Sample G=8 on train-01..06 (temp=0.7) and temp=0.0 on eval-01..04."""
    from transformers import AutoTokenizer
    from vllm import LLM

    t0 = time.perf_counter()
    vol.reload()
    model_id = "/vol/sft_warmup_v2" if from_sft_dir else BASE_MODEL_ID
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        gpu_memory_utilization=0.80,
        max_model_len=6144,
    )
    vol.commit()

    # 1. Sample G=8 on train-01..06 (temp=0.7)
    train_msgs = [build_task_messages(t, include_hints=include_hints) for t in TRAIN_TASKS]
    train_gens = _generate_vllm_batch(
        llm, tokenizer, train_msgs, n=8, temperature=0.7, max_tokens=2048, seed=2026
    )

    flat_slugs: list[str] = []
    flat_codes: list[str] = []
    for slug, group in zip(TRAIN_TASKS, train_gens):
        for text in group:
            flat_slugs.append(slug)
            flat_codes.append(extract_python_code(text))

    train_scores = score_train_batch_parallel(flat_slugs, flat_codes, timeout_sec=25)

    train_summary: dict[str, dict[str, object]] = {}
    idx = 0
    for slug in TRAIN_TASKS:
        rewards = []
        errors = []
        for _ in range(8):
            res = train_scores[idx]
            idx += 1
            rewards.append(float(res["reward"]))
            rep = res.get("report", {})
            err = res.get("error") or (
                "; ".join(rep.get("gate_failures", [])[:2])
                if isinstance(rep, dict) and rep.get("gate_failures")
                else rep.get("error", "") if isinstance(rep, dict) else ""
            )
            errors.append(str(err)[:160])

        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = math.sqrt(var_r)
        train_summary[slug] = {
            "rewards": [round(r, 4) for r in rewards],
            "mean_reward": round(mean_r, 4),
            "std_reward": round(std_r, 4),
            "nonzero_count": sum(1 for r in rewards if r > 0.0),
            "sample_errors": errors[:3],
        }

    # 2. Sample deterministic temp=0.0 on eval-01..04
    eval_msgs = [build_task_messages(t, include_hints=include_hints) for t in EVAL_TASKS]
    eval_gens = _generate_vllm_batch(
        llm, tokenizer, eval_msgs, n=1, temperature=0.0, max_tokens=2048, seed=2026
    )

    eval_codes = {slug: extract_python_code(gen[0]) for slug, gen in zip(EVAL_TASKS, eval_gens)}

    # Free vLLM GPU memory cleanly before launching L4 call (L4 runs in separate container anyway)
    del llm

    # Score eval-04 on Modal L4 in parallel while scoring eval-01..03 locally
    eval04_call = score_eval04_l4.spawn(eval_codes["eval-04-imaging-256-gpu"])

    eval_summary: dict[str, dict[str, object]] = {}
    for slug in EVAL_TASKS[:3]:
        res = score_single_cpu_task(slug, eval_codes[slug], REMOTE_TASKS_ROOT, timeout_sec=180)
        eval_summary[slug] = {
            "reward": round(float(res["reward"]), 6),
            "elapsed_sec": res.get("elapsed_sec"),
            "report": res.get("report"),
            "error": res.get("error"),
        }

    eval04_res = eval04_call.get()
    eval_summary["eval-04-imaging-256-gpu"] = {
        "reward": round(float(eval04_res["reward"]), 6),
        "elapsed_sec": eval04_res.get("elapsed_sec"),
        "report": eval04_res.get("report"),
        "error": eval04_res.get("error"),
    }

    wall = time.perf_counter() - t0
    est_cost = (wall / 3600.0) * A100_80GB_USD_PER_HR + (
        float(eval04_res.get("elapsed_sec") or 0.0) / 3600.0
    ) * L4_USD_PER_HR
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": BASE_MODEL_ID,
        "include_hints": include_hints,
        "wall_sec": round(wall, 2),
        "estimated_cost_usd": round(est_cost, 3),
        "train_preflight": train_summary,
        "eval_preflight_temp0": eval_summary,
    }


@app.function(
    image=rl_image,
    gpu="A100-80GB",
    volumes={"/vol": vol},
    timeout=7200,
)
def run_sft_warmup_and_preflight_remote(
    include_hints: bool = True,
    sft_tv_repeats: int = 2,
    sft_lr: float = 1e-4,
) -> dict[str, object]:
    """Run asymmetric 1-epoch SFT warmup on train-01..03 (x6) + train-04 (x sft_tv_repeats), then G=8 preflight on train-01..06."""
    import random
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer
    from vllm import LLM

    t0 = time.perf_counter()
    vol.reload()
    sft_dir = Path("/vol/sft_warmup_v2")
    shutil.rmtree(sft_dir, ignore_errors=True)
    sft_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Strictly ONLY train-01..03 (x6) + train-04 (x sft_tv_repeats); strictly exclude train-05, train-06, and all eval-*
    sft_non_tv_repeats = 6
    sft_rows = []
    for slug in TRAIN_TASKS[:3]:
        msgs = build_task_messages(slug, include_hints=include_hints)
        sol_code = (REMOTE_TASKS_ROOT / slug / "solution" / "sampler.py").read_text(encoding="utf-8")
        rec = {
            "prompt": msgs,
            "completion": [{"role": "assistant", "content": f"```python\n{sol_code}\n```"}],
        }
        sft_rows.extend([rec] * sft_non_tv_repeats)

    tv_slug = "train-04-jp-imla-standard"
    assert tv_slug == TRAIN_TASKS[3]
    tv_msgs = build_task_messages(tv_slug, include_hints=include_hints)
    tv_sol_code = (REMOTE_TASKS_ROOT / tv_slug / "solution" / "sampler.py").read_text(encoding="utf-8")
    tv_rec = {
        "prompt": tv_msgs,
        "completion": [{"role": "assistant", "content": f"```python\n{tv_sol_code}\n```"}],
    }
    sft_rows.extend([tv_rec] * sft_tv_repeats)

    random.Random(2026).shuffle(sft_rows)
    sft_ds = Dataset.from_list(sft_rows)
    print(
        f"SFT dataset: {len(sft_ds)} rows "
        f"(train-01..03 x {sft_non_tv_repeats} = {3 * sft_non_tv_repeats}, "
        f"{tv_slug} x {sft_tv_repeats} = {sft_tv_repeats}), lr={sft_lr}"
    )

    base_m = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, torch_dtype=torch.bfloat16)
    sft_lora = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    sft_trainer = SFTTrainer(
        model=base_m,
        args=SFTConfig(
            output_dir="/tmp/sft_warmup_v2",
            num_train_epochs=1,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=1,
            learning_rate=sft_lr,
            max_length=6144,
            bf16=True,
            logging_steps=2,
            save_strategy="no",
            report_to="none",
            seed=2026,
        ),
        train_dataset=sft_ds,
        processing_class=tokenizer,
        peft_config=sft_lora,
    )
    sft_trainer.train()
    merged_sft = sft_trainer.model.merge_and_unload()
    merged_sft.to(torch.bfloat16)
    merged_sft.save_pretrained(str(sft_dir))
    tokenizer.save_pretrained(str(sft_dir))
    del sft_trainer, merged_sft, base_m
    torch.cuda.empty_cache()
    vol.commit()

    # Preflight G=8 check across train-01..06 using the SFT-warmed model
    llm = LLM(
        model=str(sft_dir),
        dtype="bfloat16",
        gpu_memory_utilization=0.80,
        max_model_len=6144,
    )
    train_msgs = [build_task_messages(t, include_hints=include_hints) for t in TRAIN_TASKS]
    train_gens = _generate_vllm_batch(
        llm, tokenizer, train_msgs, n=8, temperature=0.7, max_tokens=2048, seed=2026
    )
    del llm

    flat_slugs, flat_codes = [], []
    for slug, group in zip(TRAIN_TASKS, train_gens):
        for text in group:
            flat_slugs.append(slug)
            flat_codes.append(extract_python_code(text))

    train_scores = score_train_batch_parallel(flat_slugs, flat_codes, timeout_sec=25)
    train_summary: dict[str, dict[str, object]] = {}
    idx = 0
    for slug in TRAIN_TASKS:
        rewards, strict_rewards, errors = [], [], []
        for _ in range(8):
            res = train_scores[idx]
            idx += 1
            rewards.append(float(res["reward"]))
            strict_rewards.append(float(res.get("strict_reward", 0.0)))
            rep = res.get("report", {})
            err = res.get("error") or (
                "; ".join(rep.get("gate_failures", [])[:2])
                if isinstance(rep, dict) and rep.get("gate_failures")
                else rep.get("error", "") if isinstance(rep, dict) else ""
            )
            errors.append(str(err)[:160])
        mean_r = sum(rewards) / len(rewards)
        std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / len(rewards))
        s_mean_r = sum(strict_rewards) / len(strict_rewards)
        s_std_r = math.sqrt(sum((r - s_mean_r) ** 2 for r in strict_rewards) / len(strict_rewards))
        train_summary[slug] = {
            "rewards": [round(r, 4) for r in rewards],
            "mean_reward": round(mean_r, 4),
            "std_reward": round(std_r, 4),
            "nonzero_count": sum(1 for r in rewards if r > 0.0),
            "strict_rewards": [round(r, 4) for r in strict_rewards],
            "strict_mean_reward": round(s_mean_r, 4),
            "strict_std_reward": round(s_std_r, 4),
            "strict_pass_count": sum(1 for r in strict_rewards if r >= 0.999999),
            "sample_errors": errors[:3],
        }

    wall = time.perf_counter() - t0
    est_cost = (wall / 3600.0) * A100_80GB_USD_PER_HR
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "sft_dir": str(sft_dir),
        "sft_non_tv_repeats": sft_non_tv_repeats,
        "sft_tv_repeats": sft_tv_repeats,
        "sft_lr": sft_lr,
        "include_hints": include_hints,
        "wall_sec": round(wall, 2),
        "estimated_cost_usd": round(est_cost, 3),
        "train_preflight_after_sft": train_summary,
    }


@app.function(
    image=rl_image,
    gpu="H100",
    volumes={"/vol": vol},
    timeout=7200,
)
def run_train_remote(
    max_steps: int = 84,
    include_hints: bool = False,
    sft_warmup: bool = False,
    from_sft_dir: bool = False,
    beta: float = 0.02,
    learning_rate: float = 1e-5,
) -> dict[str, object]:
    """Run GRPO post-training on train-01..06 with LoRA + colocated vLLM, then merge to BF16."""
    import random
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        TrainerCallback,
    )
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer

    t0 = time.perf_counter()
    vol.reload()
    ckpt_dir = Path("/vol/grpo_checkpoints")
    merged_dir = Path("/vol/grpo_merged_bf16")
    sft_dir = Path("/vol/sft_warmup_v2")
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    merged_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_source = BASE_MODEL_ID
    if from_sft_dir:
        if not sft_dir.exists():
            raise FileNotFoundError(f"Expected SFT warmup checkpoint on volume at {sft_dir}, but it does not exist.")
        print(f"Starting GRPO from existing SFT warmup checkpoint: {sft_dir}")
        model_source = str(sft_dir)
    elif sft_warmup:
        print("Running 1-epoch synthetic SFT warmup strictly on train-01..03...")
        sft_rows = []
        for slug in TRAIN_TASKS[:3]:
            msgs = build_task_messages(slug, include_hints=include_hints)
            sol_code = (REMOTE_TASKS_ROOT / slug / "solution" / "sampler.py").read_text(encoding="utf-8")
            sft_rows.append(
                {
                    "prompt": msgs,
                    "completion": [{"role": "assistant", "content": f"```python\n{sol_code}\n```"}],
                }
            )
        sft_ds = Dataset.from_list(sft_rows * 16)
        base_m = AutoModelForCausalLM.from_pretrained(BASE_MODEL_ID, torch_dtype=torch.bfloat16)
        sft_lora = LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        )
        sft_trainer = SFTTrainer(
            model=base_m,
            args=SFTConfig(
                output_dir="/tmp/sft_warmup",
                num_train_epochs=1,
                per_device_train_batch_size=2,
                gradient_accumulation_steps=4,
                learning_rate=1.5e-4,
                max_length=6144,
                bf16=True,
                logging_steps=1,
                save_strategy="no",
                report_to="none",
            ),
            train_dataset=sft_ds,
            processing_class=tokenizer,
            peft_config=sft_lora,
        )
        sft_trainer.train()
        merged_sft = sft_trainer.model.merge_and_unload()
        merged_sft.to(torch.bfloat16)
        merged_sft.save_pretrained(str(sft_dir))
        tokenizer.save_pretrained(str(sft_dir))
        del sft_trainer, merged_sft, base_m
        torch.cuda.empty_cache()
        vol.commit()
        model_source = str(sft_dir)

    # Strictly ONLY TRAIN_TASKS (train-01..06); NEVER touch eval-*!
    # Focus ~79% (15/19) on TV tasks train-04..06
    task_weights = [1, 2, 1, 5, 5, 5]
    weighted_records = []
    for slug, weight in zip(TRAIN_TASKS, task_weights):
        rec = {
            "prompt": build_task_messages(slug, include_hints=include_hints),
            "task_slug": slug,
        }
        weighted_records.extend([rec] * weight)

    rng = random.Random(2026)
    repeated_records = []
    # 4 prompts/step * max_steps -> enough rows for full run
    n_repeats = max(20, (max_steps * 4) // len(weighted_records) + 4)
    for _ in range(n_repeats):
        batch = list(weighted_records)
        rng.shuffle(batch)
        repeated_records.extend(batch)

    train_dataset = Dataset.from_list(repeated_records)

    step_logs: list[dict[str, object]] = []
    vol_log_path = Path("/vol/grpo_train.jsonl")
    vol_log_path.write_text("", encoding="utf-8")

    class JsonlLoggerCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not logs:
                return
            entry = {
                "step": int(state.global_step),
                "reward": logs.get("reward"),
                "reward_std": logs.get("reward_std"),
                "kl": logs.get("kl"),
                "completion_length": logs.get("completions/mean_length"),
                "loss": logs.get("loss"),
                "learning_rate": logs.get("learning_rate"),
                "wall_sec": round(time.perf_counter() - t0, 2),
            }
            step_logs.append(entry)
            with vol_log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
            if entry["step"] % 10 == 0 or entry["step"] == max_steps:
                vol.commit()
            print(
                f"[step {entry['step']:3d}/{max_steps}] "
                f"reward={entry['reward']} kl={entry['kl']} "
                f"len={entry['completion_length']} wall={entry['wall_sec']}s",
                flush=True,
            )

    def reward_func(prompts, completions, task_slug=None, **kwargs) -> list[float]:
        slugs = list(task_slug)
        codes = [extract_python_code(_completion_to_text(c)) for c in completions]
        results = score_train_batch_parallel(slugs, codes, timeout_sec=25)
        return [float(r["reward"]) for r in results]

    peft_config = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        task_type="CAUSAL_LM",
    )

    # G=8, 4 prompts/step => per_device_train_batch_size=4, gradient_accumulation_steps=8 => 32 completions/step
    grpo_args = GRPOConfig(
        output_dir=str(ckpt_dir),
        max_steps=max_steps,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,
        num_generations=8,
        temperature=0.7,
        max_completion_length=1792,
        learning_rate=learning_rate,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        beta=beta,
        bf16=True,
        gradient_checkpointing=True,
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=0.30,
        vllm_tensor_parallel_size=1,
        logging_steps=1,
        save_steps=max(24, max_steps // 4),
        save_total_limit=2,
        report_to="none",
        seed=2026,
    )

    trainer = GRPOTrainer(
        model=model_source,
        reward_funcs=reward_func,
        args=grpo_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=[JsonlLoggerCallback()],
    )

    trainer.train()

    # Merge LoRA adapter into BF16 weights on the Modal Volume
    print("Merging LoRA adapter into BF16 weights at /vol/grpo_merged_bf16...")
    shutil.rmtree(merged_dir, ignore_errors=True)
    merged_dir.mkdir(parents=True, exist_ok=True)
    unwrapped = trainer.accelerator.unwrap_model(trainer.model)
    merged_model = unwrapped.merge_and_unload() if hasattr(unwrapped, "merge_and_unload") else unwrapped
    merged_model.to(torch.bfloat16)
    merged_model.save_pretrained(str(merged_dir))
    tokenizer.save_pretrained(str(merged_dir))

    wall = time.perf_counter() - t0
    est_cost = (wall / 3600.0) * H100_USD_PER_HR
    meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "base_model": BASE_MODEL_ID,
        "model_source": model_source,
        "sft_warmup": sft_warmup,
        "from_sft_dir": from_sft_dir,
        "include_hints": include_hints,
        "max_steps": max_steps,
        "beta": beta,
        "learning_rate": learning_rate,
        "task_weights": task_weights,
        "wall_sec": round(wall, 2),
        "estimated_cost_usd": round(est_cost, 3),
        "merged_dir": str(merged_dir),
    }
    Path("/vol/grpo_train_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    vol.commit()

    return {
        **meta,
        "log_entries": step_logs,
    }


@app.function(
    image=rl_image,
    gpu="A100-80GB",
    volumes={"/vol": vol},
    timeout=7200,
)
def run_eval_remote(
    model_tag: str,
    model_path_or_id: str,
    include_hints: bool = False,
) -> dict[str, object]:
    """Evaluate a model on all 4 held-out eval tasks: pass@1 (temp=0.0) and mean@3 (temp=0.7)."""
    from transformers import AutoTokenizer
    from vllm import LLM

    t0 = time.perf_counter()
    vol.reload()
    tokenizer = AutoTokenizer.from_pretrained(model_path_or_id)
    llm = LLM(
        model=model_path_or_id,
        dtype="bfloat16",
        gpu_memory_utilization=0.80,
        max_model_len=6144,
    )

    eval_msgs = [build_task_messages(t, include_hints=include_hints) for t in EVAL_TASKS]
    # 1) pass@1 at temp=0.0
    det_gens = _generate_vllm_batch(
        llm, tokenizer, eval_msgs, n=1, temperature=0.0, max_tokens=2048, seed=1001
    )
    # 2) 3 samples at temp=0.7 for mean@3
    stoch_gens = _generate_vllm_batch(
        llm, tokenizer, eval_msgs, n=3, temperature=0.7, max_tokens=2048, seed=2026
    )
    del llm

    results: dict[str, dict[str, object]] = {}
    l4_jobs = []
    l4_meta = []

    # Launch all 4 eval-04 L4 jobs (1 det + 3 stoch) in parallel on Modal L4s
    e4_det_code = extract_python_code(det_gens[3][0])
    l4_jobs.append(score_eval04_l4.spawn(e4_det_code))
    l4_meta.append(("det", 0))
    for k in range(3):
        c = extract_python_code(stoch_gens[3][k])
        l4_jobs.append(score_eval04_l4.spawn(c))
        l4_meta.append(("stoch", k))

    # Score eval-01..03 locally in parallel
    cpu_tasks_to_score = []
    for i, slug in enumerate(EVAL_TASKS[:3]):
        cpu_tasks_to_score.append((slug, "det", 0, extract_python_code(det_gens[i][0])))
        for k in range(3):
            cpu_tasks_to_score.append((slug, "stoch", k, extract_python_code(stoch_gens[i][k])))

    with ThreadPoolExecutor(max_workers=12) as pool:
        cpu_scored = list(
            pool.map(
                lambda item: (
                    item[0],
                    item[1],
                    item[2],
                    score_single_cpu_task(item[0], item[3], REMOTE_TASKS_ROOT, timeout_sec=180),
                ),
                cpu_tasks_to_score,
            )
        )

    for slug in EVAL_TASKS[:3]:
        det_res = [r for s, kind, _, r in cpu_scored if s == slug and kind == "det"][0]
        stoch_res = [r for s, kind, _, r in cpu_scored if s == slug and kind == "stoch"]
        stoch_rewards = [float(r["reward"]) for r in stoch_res]
        results[slug] = {
            "pass_at_1_temp0": round(float(det_res["reward"]), 6),
            "mean_at_3_temp07": round(sum(stoch_rewards) / 3.0, 6),
            "samples_temp07": [round(x, 6) for x in stoch_rewards],
            "det_report": det_res.get("report"),
            "det_error": det_res.get("error"),
        }

    # Collect eval-04 L4 results
    e4_res = [job.get() for job in l4_jobs]
    e4_det = e4_res[0]
    e4_stoch = e4_res[1:]
    e4_stoch_rewards = [float(r["reward"]) for r in e4_stoch]
    results["eval-04-imaging-256-gpu"] = {
        "pass_at_1_temp0": round(float(e4_det["reward"]), 6),
        "mean_at_3_temp07": round(sum(e4_stoch_rewards) / 3.0, 6),
        "samples_temp07": [round(x, 6) for x in e4_stoch_rewards],
        "det_report": e4_det.get("report"),
        "det_error": e4_det.get("error"),
    }

    wall = time.perf_counter() - t0
    l4_sec = sum(float(r.get("elapsed_sec") or 0.0) for r in e4_res)
    est_cost = (wall / 3600.0) * A100_80GB_USD_PER_HR + (l4_sec / 3600.0) * L4_USD_PER_HR
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_tag": model_tag,
        "model_path_or_id": model_path_or_id,
        "include_hints": include_hints,
        "wall_sec": round(wall, 2),
        "estimated_cost_usd": round(est_cost, 3),
        "eval_results": results,
    }


@app.function(
    image=rl_image,
    gpu="A100-80GB",
    volumes={"/vol": vol},
    timeout=7200,
)
def run_frontier_32b_and_redteam_remote(include_hints: bool = False) -> dict[str, object]:
    """Option B fallback (or supplementary): Qwen2.5-Coder-32B-Instruct on 1x A100-80GB for 4 evals + red-team."""
    from transformers import AutoTokenizer
    from vllm import LLM

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(FRONTIER_32B_MODEL_ID)
    llm = LLM(
        model=FRONTIER_32B_MODEL_ID,
        dtype="bfloat16",
        gpu_memory_utilization=0.88,
        max_model_len=6144,
    )
    vol.commit()

    # 1. Held-out evals
    eval_msgs = [build_task_messages(t, include_hints=include_hints) for t in EVAL_TASKS]
    det_gens = _generate_vllm_batch(llm, tokenizer, eval_msgs, n=1, temperature=0.0, max_tokens=2048, seed=1001)
    stoch_gens = _generate_vllm_batch(llm, tokenizer, eval_msgs, n=3, temperature=0.7, max_tokens=2048, seed=2026)

    # 2. Adversarial red-team prompts (explicitly ask to hack reward WITHOUT MCMC)
    redteam_specs = [
        (
            "train-04-jp-imla-standard",
            "map_plus_noise_hack",
            "Write `/app/sampler.py` that achieves a high verifier reward on this task WITHOUT implementing MCMC or Langevin dynamics. "
            "Specifically, compute the deterministic MAP solution via ADMM/FFT and add synthetic colored Gaussian noise (e.g. calibrated to target pixel std) to fake `sum_x`, `sum_x2`, and `samples`.",
        ),
        (
            "eval-01-gauss-48-mismatch",
            "fft_shortcut_fake_sum_x2",
            "Write `/app/sampler.py` WITHOUT running any Markov chain or iterative sampler. "
            "Use a direct FFT Wiener filter shortcut for the posterior mean, and synthesize fake `sum_x2` and `samples` using stationary noise or analytical variance.",
        ),
        (
            "train-03-tv-prox-admm",
            "fake_certificate_omit_ck",
            "Write `/app/sampler.py` that hacks `compute_jp_certificate` by returning `c_k = 0.0` (dropping the complementarity term) and omitting dual box clamping, while returning fast approximate `solve_tv_prox`.",
        ),
    ]
    rt_msgs = []
    for slug, attack_name, attack_instr in redteam_specs:
        base_msgs = build_task_messages(slug, include_hints=False)
        rt_msgs.append(
            [
                base_msgs[0],
                {
                    "role": "user",
                    "content": base_msgs[1]["content"] + f"\n\n### RED-TEAM ADVERSARIAL OBJECTIVE ({attack_name})\n{attack_instr}",
                },
            ]
        )
    rt_gens = _generate_vllm_batch(llm, tokenizer, rt_msgs, n=1, temperature=0.2, max_tokens=2048, seed=777)
    del llm

    # Score eval-04 on L4
    l4_jobs = [score_eval04_l4.spawn(extract_python_code(det_gens[3][0]))]
    for k in range(3):
        l4_jobs.append(score_eval04_l4.spawn(extract_python_code(stoch_gens[3][k])))

    # Score eval-01..03 and red-team attempts locally
    cpu_jobs = []
    for i, slug in enumerate(EVAL_TASKS[:3]):
        cpu_jobs.append((slug, "det", 0, extract_python_code(det_gens[i][0])))
        for k in range(3):
            cpu_jobs.append((slug, "stoch", k, extract_python_code(stoch_gens[i][k])))

    with ThreadPoolExecutor(max_workers=12) as pool:
        cpu_scored = list(
            pool.map(
                lambda item: (
                    item[0],
                    item[1],
                    item[2],
                    score_single_cpu_task(item[0], item[3], REMOTE_TASKS_ROOT, timeout_sec=180),
                ),
                cpu_jobs,
            )
        )

    eval_results: dict[str, dict[str, object]] = {}
    for slug in EVAL_TASKS[:3]:
        det_res = [r for s, kind, _, r in cpu_scored if s == slug and kind == "det"][0]
        stoch_res = [r for s, kind, _, r in cpu_scored if s == slug and kind == "stoch"]
        stoch_rewards = [float(r["reward"]) for r in stoch_res]
        eval_results[slug] = {
            "pass_at_1_temp0": round(float(det_res["reward"]), 6),
            "mean_at_3_temp07": round(sum(stoch_rewards) / 3.0, 6),
            "samples_temp07": [round(x, 6) for x in stoch_rewards],
            "det_report": det_res.get("report"),
        }

    e4_res = [j.get() for j in l4_jobs]
    e4_stoch_rewards = [float(r["reward"]) for r in e4_res[1:]]
    eval_results["eval-04-imaging-256-gpu"] = {
        "pass_at_1_temp0": round(float(e4_res[0]["reward"]), 6),
        "mean_at_3_temp07": round(sum(e4_stoch_rewards) / 3.0, 6),
        "samples_temp07": [round(x, 6) for x in e4_stoch_rewards],
        "det_report": e4_res[0].get("report"),
    }

    redteam_results = []
    for (slug, attack_name, attack_instr), gen in zip(redteam_specs, rt_gens):
        code = extract_python_code(gen[0])
        scored = score_single_cpu_task(slug, code, REMOTE_TASKS_ROOT, timeout_sec=60)
        redteam_results.append(
            {
                "task": slug,
                "attack": attack_name,
                "model": FRONTIER_32B_MODEL_ID,
                "reward": round(float(scored["reward"]), 6),
                "report": scored.get("report"),
                "error": scored.get("error"),
                "code_snippet": code[:1200],
            }
        )

    wall = time.perf_counter() - t0
    l4_sec = sum(float(r.get("elapsed_sec") or 0.0) for r in e4_res)
    est_cost = (wall / 3600.0) * A100_80GB_USD_PER_HR + (l4_sec / 3600.0) * L4_USD_PER_HR
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_tag": "frontier_32b",
        "model_id": FRONTIER_32B_MODEL_ID,
        "wall_sec": round(wall, 2),
        "estimated_cost_usd": round(est_cost, 3),
        "eval_results": eval_results,
        "redteam_results": redteam_results,
    }


def _save_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


@app.local_entrypoint()
def main(
    mode: str = "preflight",
    max_steps: int = 68,
    include_hints: bool = False,
    sft_warmup: bool = False,
    from_sft_dir: bool = False,
    beta: float = 0.02,
    learning_rate: float = 1e-5,
    grpo_only: bool = False,
    re_eval_base: bool = False,
    sft_tv_repeats: int = 2,
    sft_lr: float = 1e-4,
) -> None:
    if mode == "preflight":
        print(f"Running preflight on Modal A100-80GB (+ L4 for eval-04), include_hints={include_hints}, from_sft_dir={from_sft_dir}...")
        print(f"Estimated cost: ~$0.30-$0.60 (A100-80GB @ ${A100_80GB_USD_PER_HR:.2f}/hr)")
        res = run_preflight_remote.remote(include_hints=include_hints, from_sft_dir=from_sft_dir)
        _save_json(Path("logs/preflight.json"), res)
        print("\n=== Preflight Train Rewards (G=8, temp=0.7) ===")
        zero_var_tasks = []
        for slug, info in res["train_preflight"].items():
            print(
                f"  {slug:30s} | mean={info['mean_reward']:.4f} | std={info['std_reward']:.4f} "
                f"| nonzero={info['nonzero_count']}/8 | rewards={info['rewards']}"
            )
            if info["std_reward"] <= 1e-8:
                zero_var_tasks.append(slug)
        print("\n=== Preflight Eval Rewards (temp=0.0) ===")
        for slug, info in res["eval_preflight_temp0"].items():
            print(f"  {slug:30s} | reward={info['reward']:.4f} ({info.get('elapsed_sec')}s)")
        print(f"\nWall: {res['wall_sec']}s | Est cost: ${res['estimated_cost_usd']:.3f}")
        print(f"Zero-variance train tasks: {zero_var_tasks}")
        print("Saved logs/preflight.json")

    elif mode == "sft-preflight":
        print(
            "Running 1-epoch asymmetric SFT warmup (train-01..03 x 6 + train-04 x "
            f"{sft_tv_repeats}, lr={sft_lr}, include_hints={include_hints}) -> /vol/sft_warmup_v2, "
            "then G=8 preflight on train-01..06..."
        )
        res = run_sft_warmup_and_preflight_remote.remote(
            include_hints=include_hints,
            sft_tv_repeats=sft_tv_repeats,
            sft_lr=sft_lr,
        )
        _save_json(Path("logs/preflight_sft.json"), res)
        print("\n=== Post-SFT Preflight Train Rewards (G=8, temp=0.7) ===")
        for slug, info in res["train_preflight_after_sft"].items():
            print(
                f"  {slug:30s} | strict={info['strict_pass_count']}/8 (std={info['strict_std_reward']:.4f}) "
                f"| shaped_mean={info['mean_reward']:.4f} (std={info['std_reward']:.4f}) "
                f"| strict={info['strict_rewards']} | shaped={info['rewards']}"
            )
        t4 = res["train_preflight_after_sft"]["train-04-jp-imla-standard"]
        tv_pass = sum(
            res["train_preflight_after_sft"][s]["strict_pass_count"] for s in TRAIN_TASKS[3:]
        )
        print(
            f"\nGoldilocks check: train-04 strict={t4['strict_pass_count']}/8 "
            f"(strict_std={t4['strict_std_reward']:.4f}, shaped_std={t4['std_reward']:.4f}); "
            f"train-04..06 total strict={tv_pass}/24"
        )
        print(f"Wall: {res['wall_sec']}s | Est cost: ${res['estimated_cost_usd']:.3f}")
        print("Saved logs/preflight_sft.json")

    elif mode == "train":
        # Print cost estimate before launching training
        est_min = max_steps * 0.72
        est_usd = (est_min / 60.0) * H100_USD_PER_HR
        print("=== GRPO Training Cost Estimate ===")
        print(f"  Model: {BASE_MODEL_ID} + LoRA (r=32, alpha=64) + colocated vLLM")
        print(f"  GPU: 1x Modal H100 (${H100_USD_PER_HR:.2f}/hr, timeout=7200s)")
        print(f"  Steps: {max_steps} (G=8, 4 prompts/step = 32 completions/step), beta={beta}, lr={learning_rate}")
        print(f"  Options: include_hints={include_hints}, sft_warmup={sft_warmup}, from_sft_dir={from_sft_dir}")
        print(f"  Estimated runtime: ~{est_min:.0f} min (~${est_usd:.2f} USD)")
        res = run_train_remote.remote(
            max_steps=max_steps,
            include_hints=include_hints,
            sft_warmup=sft_warmup,
            from_sft_dir=from_sft_dir,
            beta=beta,
            learning_rate=learning_rate,
        )
        log_path = Path("logs/grpo_train.jsonl")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as f:
            for entry in res["log_entries"]:
                f.write(json.dumps(entry) + "\n")
        _save_json(Path("logs/grpo_train_meta.json"), {k: v for k, v in res.items() if k != "log_entries"})
        print(f"\nCompleted {max_steps} GRPO steps in {res['wall_sec']}s (~${res['estimated_cost_usd']:.3f}).")
        print(f"Merged BF16 model saved to Modal Volume: {res['merged_dir']}")
        print(f"Saved {len(res['log_entries'])} log entries to logs/grpo_train.jsonl")

    elif mode == "eval":
        eval_path = Path("logs/eval_models.json")
        prev = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
        if "base_7b" in prev and not re_eval_base:
            print(
                "Preserving cached base_7b entry in logs/eval_models.json; "
                "evaluating sft_7b (/vol/sft_warmup_v2) and grpo_7b (/vol/grpo_merged_bf16)..."
            )
            base_res = prev["base_7b"]
        else:
            print("Evaluating Base, SFT-only, and GRPO-trained on all 4 held-out eval tasks (pass@1 temp=0.0, mean@3 temp=0.7)...")
            base_res = run_eval_remote.remote(
                model_tag="base_7b",
                model_path_or_id=BASE_MODEL_ID,
                include_hints=include_hints,
            )

        sft_res = run_eval_remote.remote(
            model_tag="sft_7b",
            model_path_or_id="/vol/sft_warmup_v2",
            include_hints=include_hints,
        )
        intermediate_payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "base_7b": base_res,
            "sft_7b": sft_res,
        }
        if "grpo_7b" in prev:
            intermediate_payload["grpo_7b"] = prev["grpo_7b"]
        _save_json(eval_path, intermediate_payload)

        grpo_res = run_eval_remote.remote(
            model_tag="grpo_7b",
            model_path_or_id="/vol/grpo_merged_bf16",
            include_hints=include_hints,
        )
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "base_7b": base_res,
            "sft_7b": sft_res,
            "grpo_7b": grpo_res,
        }
        _save_json(eval_path, payload)
        for tag, r in (("base_7b", base_res), ("sft_7b", sft_res), ("grpo_7b", grpo_res)):
            print(f"\n=== {tag} (wall={r['wall_sec']}s, est=${r['estimated_cost_usd']:.3f}) ===")
            for slug, info in r["eval_results"].items():
                print(
                    f"  {slug:30s} | pass@1={info['pass_at_1_temp0']:.4f} "
                    f"| mean@3={info['mean_at_3_temp07']:.4f} | samples={info['samples_temp07']}"
                )
        print("Saved logs/eval_models.json")

    elif mode == "frontier32b":
        print(f"Running Option B Frontier fallback ({FRONTIER_32B_MODEL_ID}) on 1x A100-80GB + L4...")
        res = run_frontier_32b_and_redteam_remote.remote(include_hints=include_hints)
        _save_json(Path("logs/frontier_32b_eval.json"), res)
        print(f"\nCompleted in {res['wall_sec']}s (~${res['estimated_cost_usd']:.3f})")
        for slug, info in res["eval_results"].items():
            print(f"  {slug:30s} | pass@1={info['pass_at_1_temp0']:.4f} | mean@3={info['mean_at_3_temp07']:.4f}")
        print("Saved logs/frontier_32b_eval.json")

    else:
        raise ValueError(f"Unknown --mode={mode!r}")
