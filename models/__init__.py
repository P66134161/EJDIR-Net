"""Model constructors and a common prediction interface."""

from .deepvibes import DeepVibes
from .ejdir_net import EJDIRNet
from .ijc_net import IJCNet
from .jarnet import JARNet
from .restore_gan import RestoreGAN
from .resunet_a import ResUNetA

NAMES = ("ejdir_net", "ijc_net", "restore_gan", "resunet_a", "deepvibes", "jarnet")


def build_model(name, device):
    """Build the single-channel, 512-pixel variant used in the comparison."""
    constructors = {
        "ejdir_net": EJDIRNet,
        "ijc_net": IJCNet,
        "restore_gan": lambda: RestoreGAN(device=device, imsize=(512, 512)),
        "resunet_a": lambda: ResUNetA(1, 1),
        "deepvibes": DeepVibes,
        "jarnet": JARNet,
    }
    return constructors[name]().to(device)


def predict(model, image, stage="joint"):
    """Return (scaled increments, restoration). Missing outputs are None."""
    if isinstance(model, DeepVibes):
        return model(image), None
    if isinstance(model, (ResUNetA, JARNet)):
        return None, model(image)
    if isinstance(model, RestoreGAN):
        restored, increments = model.generator(image)
        return increments, restored
    if isinstance(model, EJDIRNet):
        return model(image, encoder_only=stage == "encoder")
    return model(image)
