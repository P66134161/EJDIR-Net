"""Single-image Formosat-8 adaptation of JARNet with a frozen DeepVibes prior."""

import hashlib
import importlib.util
from pathlib import Path

import torch
from torch import nn

from geometry import PIXELS

from .deepvibes import DeepVibes

REVISION = "84a4f51663ee24499b565298f96488bfc9086cf3"
SOURCE = (
    f"https://raw.githubusercontent.com/naturezhanghn/EJM/{REVISION}/"
    "basicsr/models/archs/nafcoafftflownet_arch.py"
)
SHA256 = "040cd855495695736a2547e23d4b5a9557cc9430c60381227b624370d736bbbf"


def build_restorer():
    """Cache the authors' network definition and check its bytes before loading it."""
    directory = Path(torch.hub.get_dir()) / "jarnet" / REVISION
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "nafcoafftflownet_arch.py"
    if not path.exists():
        torch.hub.download_url_to_file(SOURCE, str(path), hash_prefix=SHA256, progress=False)
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != SHA256:
        raise RuntimeError(
            f"Unexpected JARNet source at {path}. Check the file before retrying."
        )
    spec = importlib.util.spec_from_file_location("jarnet_upstream", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load JARNet from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.NAFCoAFFTFlowNet(img_channel=1, window_size_e_fft=[64, -1, -1, -1])


def trajectory(increments):
    """Integrate line increments and remove the patch translation, in pixels."""
    offsets = increments.cumsum(1)
    return (offsets - offsets.mean(1, keepdim=True)) * PIXELS


def flow_field(offsets, width):
    """Broadcast one displacement per line into a two-channel flow field."""
    return offsets.transpose(1, 2).unsqueeze(-1).expand(-1, -1, -1, width).contiguous()


class JARNet(nn.Module):
    """Keep the prior fixed and train only the image restoration network."""

    def __init__(self):
        super().__init__()
        self.prior = DeepVibes().eval().requires_grad_(False)
        self.restorer = build_restorer()

    @torch.no_grad()
    def estimate(self, image):
        """Demean each axis over lines 2–512. Line 1 is the reference."""
        v = self.prior(image)
        v[:, 1:] -= v[:, 1:].mean(1, keepdim=True)
        return trajectory(v)

    def forward(self, image):
        """Restore the full patch using only the predicted motion."""
        flow = flow_field(self.estimate(image), image.shape[-1])
        restored, _ = self.restorer(image, flow)
        return restored
