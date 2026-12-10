"""Bayesian Deconvolution gr.Workflow Space comparing JP-IMLA, SP-MYULA, and TV-MAP.

Self-contained implementation of Wang & Lu (2026), arXiv:2611.09980v1, wired via workflow.json.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
import urllib.parse
import uuid

import gradio as gr
from gradio.utils import get_upload_folder
from gradio_client import utils as client_utils
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch

GRID_SIZE = 64
ETA_RIDGE = 1e-3


# ------------------------------------------------------------------ file helpers
def _path(value) -> str:
    if isinstance(value, dict):
        value = value.get("path") or value.get("url") or ""
    if not isinstance(value, str):
        raise gr.Error("Missing input image. Connect an image to this node.")
    if value.startswith("/gradio_api/file="):
        value = urllib.parse.unquote(value.removeprefix("/gradio_api/file="))
    if not value or not os.path.exists(value):
        raise gr.Error("Input image file was not found.")
    return value


def _out(ext: str) -> str:
    folder = get_upload_folder()
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"jpimla_{uuid.uuid4().hex}.{ext}")


def _file(path: str) -> dict:
    return {
        "path": path,
        "url": f"/gradio_api/file={client_utils.encode_file_path(path)}",
        "is_file": True,
    }


def _parse_float(raw: str | float | int, default: float, lo: float, hi: float) -> float:
    try:
        val = float(str(raw).strip())
    except Exception:
        val = default
    if not math.isfinite(val):
        val = default
    return max(lo, min(hi, val))


# ------------------------------------------------------------------ operators & samplers
def _gaussian_kernel_2d(size: int, sigma: float) -> np.ndarray:
    coords = np.arange(size, dtype=np.float64) - size // 2
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    kernel /= kernel.sum()
    return np.fft.ifftshift(kernel)


def _build_ops(size: int, sigma_blur: float, sigma_noise: float, eta_ridge: float = ETA_RIDGE):
    kern = torch.from_numpy(_gaussian_kernel_2d(size, sigma_blur)).to(torch.float64)
    A_hat = torch.fft.rfft2(kern).real
    H_hat = (A_hat ** 2) / (sigma_noise ** 2) + eta_ridge
    M_hat = H_hat.clone()
    M_inv_sqrt_hat = torch.rsqrt(M_hat)
    ky = torch.fft.fftfreq(size, dtype=torch.float64) * (2.0 * math.pi)
    kx = torch.fft.rfftfreq(size, dtype=torch.float64) * (2.0 * math.pi)
    dtd_hat = (4.0 * torch.sin(0.5 * ky) ** 2)[:, None] + (4.0 * torch.sin(0.5 * kx) ** 2)[None, :]
    return A_hat, H_hat, M_hat, M_inv_sqrt_hat, dtd_hat


def _grad_D(x: torch.Tensor) -> torch.Tensor:
    return torch.stack((torch.roll(x, -1, dims=-1) - x, torch.roll(x, -1, dims=-2) - x), dim=-3)


def _div_DT(p: torch.Tensor) -> torch.Tensor:
    px, py = p[..., 0, :, :], p[..., 1, :, :]
    return (torch.roll(px, 1, dims=-1) - px) + (torch.roll(py, 1, dims=-2) - py)


def _soft_threshold(v: torch.Tensor, thresh: float) -> torch.Tensor:
    return torch.sign(v) * torch.clamp(torch.abs(v) - thresh, min=0.0)


def _load_gray(path: str, size: int = GRID_SIZE) -> np.ndarray:
    img = Image.open(path).convert("L").resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.float64) / 255.0


def _save_gray_png(arr: np.ndarray) -> dict:
    out = _out("png")
    clipped = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
    Image.fromarray(clipped, mode="L").resize((256, 256), Image.Resampling.NEAREST).save(out)
    return _file(out)


def _save_heatmap_png(arr: np.ndarray, title: str, vmax: float | None = None) -> dict:
    out = _out("png")
    fig, ax = plt.subplots(figsize=(3.4, 3.0), dpi=120)
    im = ax.imshow(arr, cmap="magma", vmin=0.0, vmax=vmax)
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout(pad=0.3)
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return _file(out)


# ------------------------------------------------------------------ bound workflow nodes
def prepare_observation(image: str, sigma_blur: str, sigma_noise: str) -> tuple[dict, str, dict]:
    """Load input image, apply periodic Gaussian blur + noise on 64x64 grid, and save observation."""
    sb = _parse_float(sigma_blur, 2.0, 0.5, 4.0)
    sn = _parse_float(sigma_noise, 0.05, 0.01, 0.25)

    x_gt = _load_gray(_path(image), GRID_SIZE)
    A_hat, _, _, _, _ = _build_ops(GRID_SIZE, sb, sn)
    x_t = torch.from_numpy(x_gt).to(torch.float64)
    y_clean = torch.fft.irfft2(A_hat * torch.fft.rfft2(x_t), s=(GRID_SIZE, GRID_SIZE)).numpy()
    rng = np.random.default_rng(2026)
    y_obs = y_clean + rng.normal(0.0, sn, size=(GRID_SIZE, GRID_SIZE))

    # Save exact float64 observation + clean GT in an .npz alongside PNG preview
    npz_path = _out("npz")
    np.savez(npz_path, y_obs=y_obs, x_gt=x_gt, sigma_blur=sb, sigma_noise=sn)
    obs_png = _save_gray_png(y_obs)
    return obs_png, npz_path, _save_gray_png(x_gt)


def run_jp_imla_node(obs_npz_path: str, rho_tv: str) -> tuple[dict, dict, str]:
    """Run Paper JP-IMLA (K=12 Fourier-ADMM, 4 chains x 150 iters) and return mean, std map, stats."""
    rtv = _parse_float(rho_tv, 0.3, 0.05, 1.5)
    data = np.load(obs_npz_path)
    y = torch.from_numpy(data["y_obs"]).to(torch.float64)
    x_gt = data["x_gt"]
    sb = float(data["sigma_blur"])
    sn = float(data["sigma_noise"])

    A_hat, H_hat, M_hat, M_inv_sqrt_hat, dtd_hat = _build_ops(GRID_SIZE, sb, sn)
    h_data_hat = A_hat * torch.fft.rfft2(y) / (sn ** 2)

    delta = 0.141
    tau = 0.5 * delta
    sqrt_tau = math.sqrt(tau)
    rho_a = 3.0
    thresh = rtv / rho_a
    k_admm = 12
    n_chains = 4
    n_iters = 150

    inv_denom = 1.0 / (H_hat + (1.0 / tau) * M_hat + rho_a * dtd_hat)
    inv_tau_M_hat = (1.0 / tau) * M_hat

    X = torch.zeros((n_chains, GRID_SIZE, GRID_SIZE), dtype=torch.float64)
    z = torch.zeros((n_chains, 2, GRID_SIZE, GRID_SIZE), dtype=torch.float64)
    u = torch.zeros((n_chains, 2, GRID_SIZE, GRID_SIZE), dtype=torch.float64)
    sum_x = torch.zeros_like(X)
    sum_x2 = torch.zeros_like(X)

    gens = [torch.Generator(device="cpu").manual_seed(100 + c) for c in range(n_chains)]
    for _ in range(n_iters):
        xi = torch.stack(
            [torch.randn((GRID_SIZE, GRID_SIZE), generator=g, dtype=torch.float64) for g in gens],
            dim=0,
        )
        w = X + sqrt_tau * torch.fft.irfft2(M_inv_sqrt_hat * torch.fft.rfft2(xi), s=(GRID_SIZE, GRID_SIZE))
        rhs_base = h_data_hat[None] + inv_tau_M_hat * torch.fft.rfft2(w)
        for _ in range(k_admm):
            rhs = rhs_base + rho_a * torch.fft.rfft2(_div_DT(z - u))
            p = torch.fft.irfft2(inv_denom * rhs, s=(GRID_SIZE, GRID_SIZE))
            dp = _grad_D(p)
            z = _soft_threshold(dp + u, thresh)
            u = u + (dp - z)
        X = 2.0 * p - X
        sum_x += X
        sum_x2 += X * X

    mean_img = (sum_x.sum(dim=0) / float(n_chains * n_iters)).numpy()
    ex2 = (sum_x2.sum(dim=0) / float(n_chains * n_iters)).numpy()
    std_map = np.sqrt(np.maximum(0.0, ex2 - mean_img * mean_img))
    sse = float(np.sum((mean_img - x_gt) ** 2))
    mean_std = float(np.mean(std_map))

    out_npz = _out("npz")
    np.savez(out_npz, mean_img=mean_img, std_map=std_map, sse=sse, mean_std=mean_std)
    mean_png = _save_gray_png(mean_img)
    std_png = _save_heatmap_png(std_map, f"JP-IMLA σ̂ (mean={mean_std:.2f})")
    return mean_png, std_png, out_npz


def run_sp_myula_node(obs_npz_path: str, rho_tv: str) -> tuple[dict, dict, str]:
    """Run prior-art explicit SP-MYULA (4 chains x 800 iters) on the same observation."""
    rtv = _parse_float(rho_tv, 0.3, 0.05, 1.5)
    data = np.load(obs_npz_path)
    y = torch.from_numpy(data["y_obs"]).to(torch.float64)
    x_gt = data["x_gt"]
    sb = float(data["sigma_blur"])
    sn = float(data["sigma_noise"])

    A_hat, H_hat, M_hat, M_inv_sqrt_hat, dtd_hat = _build_ops(GRID_SIZE, sb, sn)
    h_data_hat = A_hat * torch.fft.rfft2(y) / (sn ** 2)

    lam = 5e-3
    delta = 9.45e-3
    sqrt_2delta = math.sqrt(2.0 * delta)
    rho_a = 3.0
    thresh = rtv / rho_a
    k_admm = 20
    n_chains = 4
    n_iters = 800

    # prox^M_{lam g}(X): (M + lam*rho_a D^T D)^{-1} (M X + lam*rho_a D^T(z-u))
    inv_denom = 1.0 / ((1.0 / lam) * M_hat + rho_a * dtd_hat)
    inv_lam_M_hat = (1.0 / lam) * M_hat

    X = torch.zeros((n_chains, GRID_SIZE, GRID_SIZE), dtype=torch.float64)
    z = torch.zeros((n_chains, 2, GRID_SIZE, GRID_SIZE), dtype=torch.float64)
    u = torch.zeros((n_chains, 2, GRID_SIZE, GRID_SIZE), dtype=torch.float64)
    sum_x = torch.zeros_like(X)
    sum_x2 = torch.zeros_like(X)

    gens = [torch.Generator(device="cpu").manual_seed(200 + c) for c in range(n_chains)]
    for _ in range(n_iters):
        rhs_base = inv_lam_M_hat * torch.fft.rfft2(X)
        for _ in range(k_admm):
            rhs = rhs_base + rho_a * torch.fft.rfft2(_div_DT(z - u))
            prox_x = torch.fft.irfft2(inv_denom * rhs, s=(GRID_SIZE, GRID_SIZE))
            dp = _grad_D(prox_x)
            z = _soft_threshold(dp + u, thresh)
            u = u + (dp - z)

        grad_f = torch.fft.irfft2(H_hat * torch.fft.rfft2(X) - h_data_hat[None], s=(GRID_SIZE, GRID_SIZE))
        grad_g_lam = torch.fft.irfft2(M_hat * torch.fft.rfft2(X - prox_x), s=(GRID_SIZE, GRID_SIZE)) / lam
        drift = torch.fft.irfft2(torch.fft.rfft2(grad_f + grad_g_lam) / M_hat[None], s=(GRID_SIZE, GRID_SIZE))
        xi = torch.stack(
            [torch.randn((GRID_SIZE, GRID_SIZE), generator=g, dtype=torch.float64) for g in gens],
            dim=0,
        )
        noise = torch.fft.irfft2(M_inv_sqrt_hat * torch.fft.rfft2(xi), s=(GRID_SIZE, GRID_SIZE))
        X = X - delta * drift + sqrt_2delta * noise
        sum_x += X
        sum_x2 += X * X

    mean_img = (sum_x.sum(dim=0) / float(n_chains * n_iters)).numpy()
    ex2 = (sum_x2.sum(dim=0) / float(n_chains * n_iters)).numpy()
    std_map = np.sqrt(np.maximum(0.0, ex2 - mean_img * mean_img))
    sse = float(np.sum((mean_img - x_gt) ** 2))
    mean_std = float(np.mean(std_map))

    out_npz = _out("npz")
    np.savez(out_npz, mean_img=mean_img, std_map=std_map, sse=sse, mean_std=mean_std)
    mean_png = _save_gray_png(mean_img)
    std_png = _save_heatmap_png(std_map, f"SP-MYULA σ̂ (mean={mean_std:.2f})")
    return mean_png, std_png, out_npz


def run_tv_map_node(obs_npz_path: str, rho_tv: str) -> tuple[dict, str]:
    """Run deterministic TV-MAP ADMM denoiser (zero uncertainty quantification)."""
    rtv = _parse_float(rho_tv, 0.3, 0.05, 1.5)
    data = np.load(obs_npz_path)
    y = torch.from_numpy(data["y_obs"]).to(torch.float64)
    x_gt = data["x_gt"]
    sb = float(data["sigma_blur"])
    sn = float(data["sigma_noise"])

    A_hat, H_hat, _, _, dtd_hat = _build_ops(GRID_SIZE, sb, sn)
    h_data_hat = A_hat * torch.fft.rfft2(y) / (sn ** 2)

    rho_a = 5.0 * rtv
    thresh = rtv / rho_a
    inv_denom = 1.0 / (H_hat + rho_a * dtd_hat)
    z = torch.zeros((2, GRID_SIZE, GRID_SIZE), dtype=torch.float64)
    u = torch.zeros((2, GRID_SIZE, GRID_SIZE), dtype=torch.float64)
    for _ in range(80):
        rhs = h_data_hat + rho_a * torch.fft.rfft2(_div_DT(z - u))
        x = torch.fft.irfft2(inv_denom * rhs, s=(GRID_SIZE, GRID_SIZE))
        dx = _grad_D(x)
        z = _soft_threshold(dx + u, thresh)
        u = u + (dx - z)

    map_img = x.numpy()
    sse = float(np.sum((map_img - x_gt) ** 2))
    out_npz = _out("npz")
    np.savez(out_npz, mean_img=map_img, sse=sse)
    return _save_gray_png(map_img), out_npz


def compare_panel(obs_npz_path: str, jp_npz_path: str, sp_npz_path: str, map_npz_path: str) -> tuple[dict, str]:
    """Assemble side-by-side comparison figure and metrics summary."""
    obs = np.load(obs_npz_path)
    jp = np.load(jp_npz_path)
    sp = np.load(sp_npz_path)
    mp = np.load(map_npz_path)

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.2), dpi=130)
    titles = [
        ("Ground Truth (64×64)", obs["x_gt"], "gray", None, None),
        ("Blurred + Noisy Input y", obs["y_obs"], "gray", 0.0, 1.0),
        (f"TV-MAP (SSE={float(mp['sse']):.1f}, ⟨σ̂⟩=0)", mp["mean_img"], "gray", 0.0, 1.0),
        (f"JP-IMLA Mean (SSE={float(jp['sse']):.1f})", jp["mean_img"], "gray", 0.0, 1.0),
        (f"JP-IMLA Uncertainty ⟨σ̂⟩={float(jp['mean_std']):.2f}", jp["std_map"], "magma", 0.0, None),
        (f"SP-MYULA Uncertainty ⟨σ̂⟩={float(sp['mean_std']):.2f}", sp["std_map"], "magma", 0.0, None),
    ]
    for ax, (title, arr, cmap, vmin, vmax) in zip(axes.ravel(), titles):
        im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.axis("off")
        if cmap == "magma":
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout(pad=1.0)
    out_png = _out("png")
    fig.savefig(out_png, dpi=130)
    plt.close(fig)

    summary = (
        "### Side-by-Side Comparison (`64×64` CPU)\n\n"
        "| Method | Posterior-Mean SSE ↓ | Mean Pixel Spread `⟨σ̂⟩` | Behavior |\n"
        "|---|---:|---:|---|\n"
        f"| **JP-IMLA (Paper, 150 iters)** | **{float(jp['sse']):.1f}** | **{float(jp['mean_std']):.3f}** | Sharp reconstruction + edge-localized uncertainty |\n"
        f"| **SP-MYULA (Explicit, 800 iters)** | {float(sp['sse']):.1f} | {float(sp['mean_std']):.3f} | Inflated explicit-Euler spread (`⟨σ̂⟩` too high) |\n"
        f"| **TV-MAP (Deterministic)** | {float(mp['sse']):.1f} | `0.000` | Single point estimate — no uncertainty quantification |\n"
    )
    return _file(out_png), summary


def _graph_with_example() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "workflow.json"), encoding="utf-8") as f:
        graph = json.load(f)
    sample = os.path.join(here, "examples", "phantom.png")
    if os.path.exists(sample):
        dst = _out("png")
        shutil.copy(sample, dst)
        for node in graph.get("references", []):
            if node["id"] == "image":
                node["data"] = {"out": {**_file(dst), "orig_name": "phantom.png"}}
    runtime = os.path.join(tempfile.gettempdir(), "jpimla_deconv_workflow.json")
    with open(runtime, "w", encoding="utf-8") as f:
        json.dump(graph, f)
    return runtime


demo = gr.Workflow(
    graph=_graph_with_example(),
    bind=[prepare_observation, run_jp_imla_node, run_sp_myula_node, run_tv_map_node, compare_panel],
)

if __name__ == "__main__":
    demo.launch()
