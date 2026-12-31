"""Train the JARNet restorer using full-image motion estimates and aligned crops."""

import csv
import math

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from dataset import RayDataset, prepare_batch
from models.jarnet import flow_field, trajectory
from weights import load_weights


def crops(x, y, prior, truth, size, step):
    """Use the same crop for both images and both full-patch trajectories."""
    generator = torch.Generator().manual_seed(1_000_000 + step)
    origins = torch.randint(x.shape[-1] - size + 1, (len(x), 2), generator=generator).tolist()

    def image(batch):
        return torch.stack(
            [a[:, r : r + size, c : c + size] for a, (r, c) in zip(batch, origins)]
        )

    def lines(batch):
        return torch.stack([a[r : r + size] for a, (r, _) in zip(batch, origins)])

    target = lines(truth).unsqueeze(2).expand(-1, -1, size, -1)
    return image(x), image(y), flow_field(lines(prior), size), target


def restoration_loss(output, target, flow, truth, features, weights):
    """Combine image, displacement, VGG feature and Fourier losses."""

    def spectrum(x):
        return torch.view_as_real(torch.fft.fft2(x))

    prediction = features(output.repeat(1, 3, 1, 1))
    reference = features(target.repeat(1, 3, 1, 1))
    return (
        weights["image"] * F.l1_loss(output, target)
        + weights["flow"] * F.l1_loss(flow, truth)
        + weights["perceptual"] * F.mse_loss(prediction, reference)
        + weights["fft"] * F.l1_loss(spectrum(output), spectrum(target))
    )


def batches(loader, device):
    """Match the training run's CPU normalization before copying to the device."""
    for batch in loader:
        yield tuple(a.to(device) for a in prepare_batch(batch, "cpu"))


@torch.inference_mode()
def validation_mae(model, loader, device):
    """Select checkpoints on restored full patches without clipping."""
    model.eval()
    total = 0.0
    for x, _, y in batches(loader, device):
        total += (model(x) - y).abs().mean((1, 2, 3)).double().sum().item()
    return total / len(loader.dataset)


def train_restorer(model, cfg, args, device, directory):
    """Optimize JARNet alone with a cosine schedule indexed by optimizer step."""
    from torchvision.models import VGG19_Weights, vgg19

    prior = load_weights("deepvibes", args.weights, args.repo_id)
    model.prior.load_state_dict(prior)
    model.prior.eval()
    features = (
        vgg19(weights=VGG19_Weights.DEFAULT)
        .features[:15]
        .eval()
        .requires_grad_(False)
        .to(device)
    )
    train = RayDataset(args.data, "train")
    validation = DataLoader(
        RayDataset(args.data, "val"), batch_size=1, num_workers=cfg["workers"]
    )
    network = model.restorer
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, cfg["steps"], eta_min=cfg["eta_min"]
    )

    directory.mkdir(parents=True, exist_ok=False)
    log = directory / "jarnet.csv"
    log.write_text("stage,epoch,train_loss,val_loss,lr,critic_loss,psnr_db,ssim\n")
    best = anchor = math.inf
    step = epoch = stale = 0
    while step < cfg["steps"]:
        network.train()
        generator = torch.Generator().manual_seed(cfg["seed"] + epoch)
        order = torch.randperm(len(train), generator=generator).tolist()
        loader = DataLoader(
            train, batch_size=cfg["batch_size"], sampler=order, num_workers=cfg["workers"]
        )
        total = count = 0
        for x, v, y in batches(loader, device):
            x, y, flow, truth = crops(
                x, y, model.estimate(x), trajectory(v), cfg["crop_size"], step
            )
            optimizer.zero_grad(set_to_none=True)
            restored, refined = network(x, flow)
            loss = restoration_loss(restored, y, refined, truth, features, cfg["loss_weights"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                network.parameters(), cfg["clip"], error_if_nonfinite=True
            )
            optimizer.step()
            schedule.step()
            total += loss.item() * len(x)
            count += len(x)
            step += 1
            if step == cfg["steps"]:
                break

        epoch += 1
        mae = validation_mae(model, validation, device)
        if not math.isfinite(mae):
            raise FloatingPointError("Non-finite validation MAE")
        with log.open("a", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerow(
                [
                    "restorer",
                    epoch,
                    total / count,
                    mae,
                    schedule.get_last_lr()[0],
                    None,
                    None,
                    None,
                ]
            )
        print(
            f"epoch {epoch:02d}  train {total / count:.6f}  validation MAE {mae:.6f}",
            flush=True,
        )
        if mae < best:
            best = mae
            torch.save(network.state_dict(), directory / "jarnet.pth")
        if mae <= anchor * (1 - cfg["min_gain"]):
            anchor, stale = mae, 0
        else:
            stale += 1
            if stale >= cfg["patience"]:
                break
