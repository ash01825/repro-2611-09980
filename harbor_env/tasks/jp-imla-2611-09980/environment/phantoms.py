"""256x256 test phantoms matching Wang & Lu (2026): geometric, shepp_logan, cameraman."""

import numpy as np
from skimage import data, transform


def make_geometric(size: int = 256) -> np.ndarray:
    """Four-region geometric phantom reconstructed from Figure 7 / Figure 17:
    background 0.0, central disk 1.0, overlapping rectangle 0.6, two small disks 0.8.
    """
    img = np.zeros((size, size), dtype=np.float64)
    yy, xx = np.ogrid[:size, :size]
    yn = yy / float(size)
    xn = xx / float(size)

    # Central circle (val = 1.0)
    mask_main = (yn - 0.50) ** 2 + (xn - 0.50) ** 2 <= 0.23 ** 2
    img[mask_main] = 1.0

    # Top-right overlapping rectangle (val = 0.6)
    y0, y1 = int(round(0.238 * size)), int(round(0.386 * size))
    x0, x1 = int(round(0.389 * size)), int(round(0.701 * size))
    img[y0:y1, x0:x1] = 0.6

    # Two small circles (val = 0.8) at (80, 180) and (180, 80) on 256x256
    mask_tr = (yn - 0.3125) ** 2 + (xn - 0.703125) ** 2 <= 0.055 ** 2
    mask_bl = (yn - 0.703125) ** 2 + (xn - 0.3125) ** 2 <= 0.055 ** 2
    img[mask_tr] = 0.8
    img[mask_bl] = 0.8
    return img


def make_shepp_logan(size: int = 256) -> np.ndarray:
    sl = data.shepp_logan_phantom().astype(np.float64)
    if sl.shape != (size, size):
        sl = transform.resize(sl, (size, size), anti_aliasing=True)
    return np.clip(sl, 0.0, 1.0)


def make_cameraman(size: int = 256) -> np.ndarray:
    cam = data.camera().astype(np.float64) / 255.0
    if cam.shape != (size, size):
        cam = transform.resize(cam, (size, size), anti_aliasing=True)
    return np.clip(cam, 0.0, 1.0)


def get_phantom(name: str, size: int = 256) -> np.ndarray:
    key = name.lower().replace("-", "_")
    if key == "geometric":
        return make_geometric(size)
    if key == "shepp_logan":
        return make_shepp_logan(size)
    if key == "cameraman":
        return make_cameraman(size)
    raise ValueError(f"Unknown phantom: {name}")
