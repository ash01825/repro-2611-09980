"""Fourier-diagonal forward operator, preconditioner, and periodic TV operators."""

from dataclasses import dataclass
import math
import numpy as np
import torch


def gaussian_kernel_2d(size: int, sigma: float) -> np.ndarray:
    """Centered periodic 2D Gaussian blur kernel normalized to sum to 1."""
    coords = np.arange(size, dtype=np.float64) - size // 2
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    kernel = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2))
    kernel /= kernel.sum()
    return np.fft.ifftshift(kernel)


@dataclass
class DeconvOperators:
    size: int
    sigma_blur: float
    sigma_noise: float
    eta_ridge: float
    rho_tv: float
    device: torch.device
    dtype: torch.dtype
    A_hat: torch.Tensor       # real (n, n//2+1)
    H_hat: torch.Tensor       # real (n, n//2+1), eigenvalues of H = A^T A / sigma^2 + eta I
    M_hat: torch.Tensor       # real (n, n//2+1), M = H
    M_inv_sqrt_hat: torch.Tensor  # real (n, n//2+1)
    dtd_hat: torch.Tensor     # real (n, n//2+1), eigenvalues of D^T D

    @classmethod
    def build(
        cls,
        size: int = 256,
        sigma_blur: float = 2.0,
        sigma_noise: float = 0.05,
        eta_ridge: float = 1e-3,
        rho_tv: float = 0.3,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float64,
        preconditioner: str = "H",
        eta_M: float | None = None,
        M_hat_override: torch.Tensor | None = None,
    ) -> "DeconvOperators":
        dev = torch.device(device)
        kern = torch.from_numpy(gaussian_kernel_2d(size, sigma_blur)).to(device=dev, dtype=dtype)
        # Kernel is symmetric around (0,0), so rfft2 is real up to 1e-16
        A_hat = torch.fft.rfft2(kern).real
        H_hat = (A_hat ** 2) / (sigma_noise ** 2) + eta_ridge
        if M_hat_override is not None:
            M_hat = M_hat_override.to(device=dev, dtype=dtype).clone()
        elif preconditioner == "H":
            M_hat = H_hat.clone()
        elif preconditioner == "I":
            M_hat = torch.ones_like(H_hat)
        elif preconditioner == "damped":
            eta_m_val = 10.0 * eta_ridge if eta_M is None else float(eta_M)
            M_hat = (A_hat ** 2) / (sigma_noise ** 2) + eta_m_val
        else:
            raise ValueError(f"Unknown preconditioner mode: {preconditioner!r}")
        M_inv_sqrt_hat = torch.rsqrt(M_hat)

        ky = torch.fft.fftfreq(size, device=dev, dtype=dtype) * (2.0 * math.pi)
        kx = torch.fft.rfftfreq(size, device=dev, dtype=dtype) * (2.0 * math.pi)
        dtd_hat = (4.0 * torch.sin(0.5 * ky) ** 2)[:, None] + (4.0 * torch.sin(0.5 * kx) ** 2)[None, :]

        return cls(
            size=size,
            sigma_blur=sigma_blur,
            sigma_noise=sigma_noise,
            eta_ridge=eta_ridge,
            rho_tv=rho_tv,
            device=dev,
            dtype=dtype,
            A_hat=A_hat,
            H_hat=H_hat,
            M_hat=M_hat,
            M_inv_sqrt_hat=M_inv_sqrt_hat,
            dtd_hat=dtd_hat,
        )

    def apply_A(self, x: torch.Tensor) -> torch.Tensor:
        return torch.fft.irfft2(self.A_hat * torch.fft.rfft2(x), s=(self.size, self.size))

    def apply_H(self, x: torch.Tensor) -> torch.Tensor:
        return torch.fft.irfft2(self.H_hat * torch.fft.rfft2(x), s=(self.size, self.size))

    def apply_M_inv_sqrt(self, xi: torch.Tensor) -> torch.Tensor:
        return torch.fft.irfft2(self.M_inv_sqrt_hat * torch.fft.rfft2(xi), s=(self.size, self.size))

    def apply_M_inv(self, x: torch.Tensor) -> torch.Tensor:
        return torch.fft.irfft2(torch.fft.rfft2(x) / self.M_hat, s=(self.size, self.size))

    def apply_M(self, x: torch.Tensor) -> torch.Tensor:
        return torch.fft.irfft2(self.M_hat * torch.fft.rfft2(x), s=(self.size, self.size))

    @staticmethod
    def grad_D(x: torch.Tensor) -> torch.Tensor:
        """Periodic forward differences -> shape (2, ..., H, W) or (..., 2, H, W).
        Here returns shape (2, H, W) for single image or (..., 2, H, W) along dim=-3.
        """
        dx = torch.roll(x, shifts=-1, dims=-1) - x
        dy = torch.roll(x, shifts=-1, dims=-2) - x
        return torch.stack((dx, dy), dim=-3)

    @staticmethod
    def div_DT(p: torch.Tensor) -> torch.Tensor:
        """Adjoint D^T of periodic forward differences."""
        px = p[..., 0, :, :]
        py = p[..., 1, :, :]
        tx = torch.roll(px, shifts=1, dims=-1) - px
        ty = torch.roll(py, shifts=1, dims=-2) - py
        return tx + ty

    def make_observation(self, x_star: np.ndarray, obs_seed: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate blurred + Gaussian noisy observation y and precomputed h_data = A^T y / sigma^2."""
        x_gt = torch.from_numpy(x_star).to(device=self.device, dtype=self.dtype)
        rng = np.random.default_rng(obs_seed)
        noise = torch.from_numpy(rng.normal(0.0, self.sigma_noise, size=x_star.shape)).to(
            device=self.device, dtype=self.dtype
        )
        y = self.apply_A(x_gt) + noise
        y_hat = torch.fft.rfft2(y)
        h_data_hat = self.A_hat * y_hat / (self.sigma_noise ** 2)
        return x_gt, y, h_data_hat

    def f_val(self, x: torch.Tensor, y: torch.Tensor) -> float:
        res = self.apply_A(x) - y
        return float(0.5 * torch.sum(res * res) / (self.sigma_noise ** 2) + 0.5 * self.eta_ridge * torch.sum(x * x))

    def tv_val(self, x: torch.Tensor) -> float:
        return float(self.rho_tv * torch.sum(torch.abs(self.grad_D(x))))

    @property
    def m_M(self) -> float:
        """Minimum generalized eigenvalue min_k (H_hat_k / M_hat_k)."""
        return float(torch.min(self.H_hat / self.M_hat))

    @property
    def L_M(self) -> float:
        """Maximum generalized eigenvalue max_k (H_hat_k / M_hat_k)."""
        return float(torch.max(self.H_hat / self.M_hat))

    def m_norm_sq(self, v: torch.Tensor) -> float:
        v_hat = torch.fft.rfft2(v)
        # Use Parseval on rfft2? Easier and exact: <v, M v>
        Mv = self.apply_M(v)
        return float(torch.sum(v * Mv))

    def m_inv_norm_sq(self, v: torch.Tensor) -> float:
        Minv_v = self.apply_M_inv(v)
        return float(torch.sum(v * Minv_v))
