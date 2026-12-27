"""Restore a PAN patch or aggregate metrics on a geographic split."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import tifffile
import torch
from torch.utils.data import DataLoader
from torchmetrics.functional.image import structural_similarity_index_measure

from dataset import DATA, ROOT, RayDataset, prepare_batch, read_image
from geometry import SCALE
from models import NAMES, build_model, predict


def load_model(name, args):
    """Prefer a local state dict. Verify any downloaded release against its digest."""
    path = args.weights / f"{name}.pth"
    if not path.is_file():
        if not args.repo_id:
            raise FileNotFoundError(f"Missing {path}. Supply --weights or --repo-id.")
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(repo_id=args.repo_id, filename=path.name))
        expected = json.loads((ROOT / "configs/weights.json").read_text())[name]
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"The downloaded file differs from the published {name} weights.")
    model = build_model(name, args.device)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def save_patch(model, name, args):
    """Save the available outputs for one patch, with increments in radians."""
    x = read_image(args.input).unsqueeze(0).to(args.device).float() / 255
    v, image = predict(model, x)
    stem = args.output / f"{args.input.stem}_{name}"
    if v is not None:
        np.save(f"{stem}_increments.npy", v[0].cpu().numpy() / SCALE)
    if image is not None:
        pixels = image[0, 0].clamp(0, 1).mul(255).round().byte().cpu().numpy()
        tifffile.imwrite(f"{stem}.tif", pixels, metadata=None)


def scores(model, loader, device):
    """Average per-patch scores without clipping the floating-point predictions."""
    angle_sum = image_sum = None
    count = 0
    for batch in loader:
        x, angles, target = prepare_batch(batch, device)
        v, image = (torch.zeros_like(angles), x) if model is None else predict(model, x)
        if v is not None:
            err = (v - angles).abs().mean(1) * (1e6 / SCALE)
            batch_sum = torch.cat((err, err.mean(1, keepdim=True)), dim=1).double().sum(0)
            angle_sum = batch_sum if angle_sum is None else angle_sum + batch_sum
        if image is not None:
            diff = (image - target).flatten(1)
            mae = diff.abs().mean(1)
            psnr = -10 * diff.square().mean(1).log10()
            ssim = structural_similarity_index_measure(
                image, target, data_range=1.0, reduction="none"
            )
            batch_sum = torch.stack((mae, psnr, ssim.reshape(-1)), 1).double().sum(0)
            image_sum = batch_sum if image_sum is None else image_sum + batch_sum
        count += len(x)
    if not count:
        raise ValueError("The requested split is empty.")
    angular = [None] * 3
    if angle_sum is not None:
        angular = (angle_sum / count).tolist()
    quality = [None] * 3 if image_sum is None else (image_sum / count).tolist()
    return [count] + ["" if x is None else format(x, ".10g") for x in angular + quality]


@torch.inference_mode()
def main():
    """Choose one input image or a split. The latter writes a single CSV."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=(*NAMES, "all"), default="ejdir_net")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--input", type=Path)
    mode.add_argument("--split", choices=("val", "test"))
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--weights", type=Path, default=ROOT / "checkpoints")
    parser.add_argument("--repo-id", default=os.getenv("EJDIR_MODEL_REPO"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("runs/inference"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    names = (
        ("resunet_a", "ijc_net", "restore_gan", "deepvibes", "ejdir_net")
        if args.model == "all"
        else [args.model]
    )
    if args.input:
        for name in names:
            save_patch(load_model(name, args), name, args)
        return

    loader = DataLoader(
        RayDataset(args.data, args.split), batch_size=args.batch_size, num_workers=args.workers
    )
    rows = [["input", *scores(None, loader, args.device)]]
    for name in names:
        print(f"Scoring {name} on {args.split}", flush=True)
        rows.append([name, *scores(load_model(name, args), loader, args.device)])
    with (args.output / "comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "model",
                "patches",
                "roll_mae_urad",
                "pitch_mae_urad",
                "mean_mae_urad",
                "image_mae",
                "psnr_db",
                "ssim",
            ]
        )
        writer.writerows(rows)


if __name__ == "__main__":
    main()
