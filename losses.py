"""Objectives for EJDIR-Net and the single-network baselines."""

from torch.nn import functional as F

from geometry import PIXELS


def displacement_loss(prediction, reference):
    """Mean absolute trajectory drift in pixels after removing translation."""
    error = (prediction - reference).cumsum(dim=1) * PIXELS
    return (error - error.mean(dim=1, keepdim=True)).abs().mean()


def objective(name, stage, prediction, angles, target, *, training):
    """Compute the stage loss. The drift penalty applies only during training."""
    vector, image = prediction
    if name == "deepvibes":
        return F.l1_loss(vector, angles)
    if name == "ijc_net":
        return 0.25 * F.mse_loss(vector, angles) + 0.75 * F.mse_loss(image, target)
    if name != "ejdir_net" or stage == "decoder":
        return F.l1_loss(image, target)
    loss = F.l1_loss(vector, angles)
    if training:
        loss = loss + 0.1 * displacement_loss(vector, angles)
    if stage == "joint":
        loss = loss + F.l1_loss(image, target)
    return loss
