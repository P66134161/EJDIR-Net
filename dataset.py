"""Fixed geographic split of the paired pushbroom dataset."""

import csv
from pathlib import Path

import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset

from geometry import SCALE

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "ray_trac"


def read_image(path):
    """Load an 8-bit PAN patch as a byte tensor of shape (1, 512, 512)."""
    image = tifffile.imread(path)
    if image.shape != (512, 512) or image.dtype != np.uint8:
        raise ValueError(f"Expected a 512 x 512 uint8 grayscale TIFF: {path}")
    return torch.from_numpy(image).unsqueeze(0)


def prepare_batch(batch, device):
    """Scale on the compute device to match the reference evaluation."""
    x, angles, target = batch
    return (
        x.to(device).float() / 255,
        angles.to(device).float() * SCALE,
        target.to(device).float() / 255,
    )


class RayDataset(Dataset):
    """Pair each degraded tile with its line increments and shared clean target."""

    def __init__(self, root, split, *, pose_only=False):
        self.root = Path(root)
        self.pose_only = pose_only
        with (ROOT / "dataset" / "split.csv").open(newline="") as f:
            self.tiles = [
                f"PAN_{r['row']}_{r['column']}"
                for r in csv.DictReader(f)
                if r["split"] == split
            ]
        if not self.tiles:
            raise ValueError(f"Unknown split {split!r}")
        self.levels = [self.root / f"jitter_{i / 10:.1f}m" for i in range(1, 16)]

    def __len__(self):
        return len(self.levels) * len(self.tiles)

    def __getitem__(self, index):
        level, tile = divmod(index, len(self.tiles))
        stem = self.tiles[tile]
        folder = self.levels[level]
        image = read_image(folder / f"{stem}_jitter.tif")
        target = (
            torch.empty(0)
            if self.pose_only
            else read_image(self.root / "stable" / f"{stem}_stable.tif")
        )
        angles = np.load(folder / f"{stem}_relative.npy", allow_pickle=False)
        if angles.shape != (512, 2):
            raise ValueError(f"Invalid line increments in {folder / stem}")
        return image, torch.from_numpy(angles), target
