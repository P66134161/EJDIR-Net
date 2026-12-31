"""Local checkpoints and verified downloads from Hugging Face."""

import hashlib
import json
from pathlib import Path

import torch

from dataset import ROOT


def load_weights(name, weights, repo_id):
    """Prefer a local state dict. Verify any downloaded release against its digest."""
    path = weights / f"{name}.pth"
    if not path.is_file():
        if not repo_id:
            raise FileNotFoundError(f"Missing {path}. Supply --weights or --repo-id.")
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(repo_id=repo_id, filename=path.name))
        expected = json.loads((ROOT / "configs/weights.json").read_text())[name]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"The downloaded file differs from the published {name} weights.")
    return torch.load(path, map_location="cpu", weights_only=True)
