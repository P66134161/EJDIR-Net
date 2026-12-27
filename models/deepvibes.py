import itertools

from torch import nn


class ElementaryBlock(nn.Sequential):
    """Reduce the across-track width while retaining all scan lines."""

    def __init__(self, channels, out_channels):
        layers = []
        for _ in range(4):
            layers.extend([nn.Conv2d(channels, channels, 3, padding=1), nn.PReLU()])
        super().__init__(
            *layers,
            nn.Conv2d(channels, out_channels, 3, stride=(1, 2), padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.PReLU(),
        )


class DeepVibes(nn.Module):
    """Predict two normalized angle increments per line from a single PAN image."""

    def __init__(self):
        super().__init__()
        channels = [32, 64, 128, 256, 128, 64, 32]
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.PReLU(),
            *(ElementaryBlock(a, b) for a, b in itertools.pairwise(channels)),
            nn.Conv2d(32, 1, 3, padding=1),
            nn.AdaptiveAvgPool2d((None, 2)),
            nn.Tanh(),
        )

    def forward(self, image):
        """Map a (B, 1, H, W) image to (B, H, 2) roll and pitch increments."""
        return self.encoder(image).squeeze(1)
