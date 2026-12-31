"""Train a model on the fixed geographic split."""

import argparse
import csv
import math
import os
from pathlib import Path

import torch
import yaml
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchmetrics.functional.image import structural_similarity_index_measure

from dataset import DATA, ROOT, RayDataset, prepare_batch
from losses import objective
from models import NAMES, build_model, predict


def train_epoch(model, loader, optimizer, device, name, stage, accumulation):
    """Average gradients over the actual number of patches in each update."""
    model.train()
    if stage in ("encoder", "decoder"):
        model.groups["decoder" if stage == "encoder" else "encoder"].eval()
    total = 0.0
    optimizer.zero_grad(set_to_none=True)
    for i, batch in enumerate(loader):
        x, v, y = prepare_batch(batch, device)
        loss = objective(name, stage, predict(model, x, stage), v, y, training=True)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss")
        total += loss.item() * len(x)
        start = i // accumulation * accumulation * loader.batch_size
        size = min(loader.batch_size * accumulation, len(loader.dataset) - start)
        (loss * (len(x) / size)).backward()
        if (i + 1) % accumulation == 0 or i + 1 == len(loader):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    return total / len(loader.dataset), None


def train_gan(model, loader, optimizers, device):
    """Update the critic every batch and the generator every fifth batch."""
    opt_g, opt_d = optimizers
    model.train()
    gen_total = critic_total = count = 0
    for i, batch in enumerate(loader, 1):
        x, v, y = prepare_batch(batch, device)
        opt_d.zero_grad(set_to_none=True)
        with torch.no_grad():
            fake, _ = model.generator(x)
        gp = model.gradient_penalty(y, fake)
        critic = model.discriminator_loss(model.discriminator(y), model.discriminator(fake), gp)
        if not torch.isfinite(critic):
            raise FloatingPointError("Non-finite critic loss")
        critic.backward()
        opt_d.step()
        critic_total += critic.item() * len(x)
        if i % 5 and i != len(loader):
            continue
        opt_g.zero_grad(set_to_none=True)
        model.discriminator.requires_grad_(False)
        image, vector = model.generator(x)
        with torch.no_grad():
            _, target = model.discriminator(y, return_feature=True)
        _, features = model.discriminator(image, return_feature=True)
        loss = F.mse_loss(features, target) + F.l1_loss(image, y) + 100 * F.mse_loss(vector, v)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite generator loss")
        loss.backward()
        opt_g.step()
        model.discriminator.requires_grad_(True)
        gen_total += loss.item() * len(x)
        count += len(x)
    return gen_total / count, critic_total / len(loader.dataset)


@torch.inference_mode()
def validate(model, loader, device, name, stage):
    """Compute validation loss and, for restoration stages, selection metrics."""
    model.eval()
    total = 0.0
    values = []
    for batch in loader:
        x, v, y = prepare_batch(batch, device)
        pred = predict(model, x, stage)
        total += objective(name, stage, pred, v, y, training=False).item() * len(x)
        if name == "ejdir_net" and stage != "encoder":
            psnr = -10 * (pred[1] - y).flatten(1).square().mean(1).log10()
            ssim = structural_similarity_index_measure(
                pred[1], y, data_range=1.0, reduction="none"
            )
            values.append(torch.stack((psnr, ssim.reshape(-1)), 1))
    quality = torch.cat(values).double().mean(0).tolist() if values else None
    return total / len(loader.dataset), quality


def train_stage(model, cfg, stage, lr, data, log, weights, device):
    """Fit a stage, preserving its best parameters for the next stage."""
    name = cfg["model"]
    staged = name == "ejdir_net"
    model.requires_grad_(True)
    if stage in ("encoder", "decoder"):
        model.requires_grad_(False)
        model.groups[stage].requires_grad_(True)
    if staged:
        torch.manual_seed(cfg["seed"])
    loaders = []
    for split in ("train", "val"):
        ds = RayDataset(data, split, pose_only=(stage == "encoder" or name == "deepvibes"))
        loaders.append(
            DataLoader(
                ds,
                batch_size=cfg["batch_size"],
                shuffle=split == "train",
                num_workers=cfg["workers"],
                persistent_workers=cfg["workers"] > 0,
                pin_memory=device.type == "cuda",
            )
        )
    train, val = loaders
    if name == "restore_gan":
        optimizers = [
            torch.optim.Adam(m.parameters(), lr=lr, betas=(0.5, 0.9))
            for m in (model.generator, model.discriminator)
        ]
    else:
        optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.5, patience=1, threshold=0.005
        )

    best_loss = anchor = math.inf
    best_pair = None
    stale = 0
    for epoch in range(1, cfg["epochs"] + 1):
        if name == "restore_gan":
            loss, critic = train_gan(model, train, optimizers, device)
        else:
            if epoch == cfg.get("reset_adam_at"):
                optimizer.state.clear()
            lr = optimizer.param_groups[0]["lr"]
            loss, critic = train_epoch(
                model, train, optimizer, device, name, stage, cfg["accumulation"]
            )
        val_loss, pair = validate(model, val, device, name, stage)
        if not math.isfinite(val_loss):
            raise FloatingPointError("Non-finite validation loss")
        if name != "restore_gan":
            scheduler.step(val_loss)
        row = [stage, epoch, loss, val_loss, lr, critic, *(pair or [None, None])]
        with log.open("a", newline="") as f:
            csv.writer(f, lineterminator="\n").writerow(row)
        print(f"{stage} {epoch:02d}  train {loss:.6f}  validation {val_loss:.6f}", flush=True)
        # Keep the incumbent if PSNR and SSIM favor different epochs.
        improved = val_loss < best_loss
        if pair:
            improved = best_pair is None or (
                pair != best_pair and all(a >= b for a, b in zip(pair, best_pair))
            )
        if improved:
            best_loss, best_pair = val_loss, pair
            torch.save(model.state_dict(), weights)
        if val_loss < anchor and val_loss <= 0.995 * anchor:
            anchor, stale = val_loss, 0
        else:
            stale += 1
        if staged and stale >= 3:
            break
    model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))


def main():
    """Run a single baseline or the three successive EJDIR-Net stages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--weights",
        type=Path,
        default=ROOT / "checkpoints",
        help="Directory containing deepvibes.pth for JARNet",
    )
    parser.add_argument(
        "--repo-id",
        default=os.getenv("EJDIR_MODEL_REPO"),
        help="Hub repository for the DeepVibes prior",
    )
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf8"))
    name = cfg["model"]
    if name not in NAMES:
        parser.error("Unknown model")
    device = torch.device(args.device)
    torch.manual_seed(cfg["seed"])
    model = build_model(name, device)
    directory = args.output / name
    if name == "jarnet":
        from train_jarnet import train_restorer

        return train_restorer(model, cfg, args, device, directory)
    directory.mkdir(parents=True, exist_ok=False)
    log = directory / f"{name}.csv"
    log.write_text("stage,epoch,train_loss,val_loss,lr,critic_loss,psnr_db,ssim\n")
    for stage, lr in cfg["stages"].items():
        train_stage(model, cfg, stage, lr, args.data, log, directory / f"{name}.pth", device)


if __name__ == "__main__":
    main()
