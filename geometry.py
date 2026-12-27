"""Line-wise geometric correction for the Formosat-8 benchmark."""

import torch
from torch.nn import functional as F

SCALE = 1_500_000
PIXELS = 561_000 / SCALE  # nominal height divided by GSD (1 m) and label scale


def resample_with_jitter(image, jitter_vectors):
    """Undo line-dependent motion in a batch of panchromatic images.

    image has shape (B, 1, H, W). jitter_vectors contains scaled roll and
    pitch increments (B, H, 2). The output retains the input size.
    """
    _, _, height, width = image.shape
    # Integration recovers relative motion up to a constant translation.
    offsets = jitter_vectors.cumsum(dim=1)
    offsets = offsets - offsets.mean(dim=1, keepdim=True)
    dx, dy = (offsets * 561_000 / SCALE).unbind(-1)
    shift = torch.stack((2 * dx / (width - 1), 2 * dy / (height - 1)), dim=-1)
    y = torch.linspace(-1, 1, height, device=image.device, dtype=image.dtype)
    x = torch.linspace(-1, 1, width, device=image.device, dtype=image.dtype)
    rows, cols = torch.meshgrid(y, x, indexing="ij")
    grid = torch.stack((cols, rows), dim=-1) - shift.unsqueeze(2)
    return F.grid_sample(image, grid, mode="bicubic", padding_mode="border", align_corners=True)
