import torch
from torch import nn

from geometry import PIXELS, resample_with_jitter


class TemporalBlock(nn.Module):
    """Mix neighboring scan lines with a dilated residual convolution."""

    def __init__(self, dilation):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, 96),
            nn.Conv1d(
                96, 96, 5, dilation=dilation, padding=2 * dilation, padding_mode="replicate"
            ),
            nn.GELU(),
            nn.Conv1d(96, 96, 1),
        )

    def forward(self, x):
        return x + self.net(x)


class Trajectory(nn.Module):
    """Estimate normalized roll and pitch increments, one pair per scan line."""

    def __init__(self):
        super().__init__()
        layers = []
        self.preprocess = nn.Identity()
        c = 2
        for width in (16, 32, 48, 64, 80, 96):
            layers.extend(
                [
                    nn.Conv2d(c, width, (3, 5), (1, 2), (1, 2), padding_mode="reflect"),
                    nn.GroupNorm(4, width),
                    nn.GELU(),
                ]
            )
            c = width
        self.strips = nn.Sequential(*layers)
        self.temporal = nn.Sequential(
            *(TemporalBlock(d) for d in (1, 2, 4, 8, 16, 32, 64)), nn.Conv1d(96, 2, 1)
        )
        nn.init.normal_(self.temporal[-1].weight, std=0.001)
        nn.init.zeros_(self.temporal[-1].bias)

    def forward(self, x):
        x = self.preprocess(x)
        dy = torch.diff(x, dim=2, prepend=x[:, :, :1])
        features = self.strips(torch.cat((x, dy * 5), 1)).mean(-1)
        d = self.temporal(features).transpose(1, 2)
        # A patch cannot determine the absolute pointing offset.
        d = d - d.mean(1, keepdim=True)
        return torch.diff(d, dim=1, prepend=d[:, :1]) / PIXELS


class Residual(nn.Module):
    """Refine image features with a pair of spatial convolutions."""

    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
        )

    def forward(self, x):
        return x + self.net(x)


class Restoration(nn.Module):
    """Predict a bounded residual from the raw and aligned images."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 24, 3, padding=1), Residual(24))
        self.low = nn.Sequential(
            nn.PixelUnshuffle(2),
            nn.Conv2d(96, 48, 1),
            *(Residual(48) for _ in range(5)),
            nn.Conv2d(48, 96, 1),
            nn.PixelShuffle(2),
        )
        self.out = nn.Sequential(Residual(24), nn.Conv2d(24, 1, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, aligned):
        h = self.stem(torch.cat((x, aligned, aligned - x), 1))
        return aligned + 0.5 * torch.tanh(self.out(h + self.low(h)))


class EJDIRNet(nn.Module):
    """Estimate jitter, resample the input and recover image detail."""

    def __init__(self):
        super().__init__()
        self.groups = nn.ModuleDict({"encoder": Trajectory(), "decoder": Restoration()})

    def forward(self, x, encoder_only=False):
        """Return normalized increments and the restored image. Skip the decoder for pose training."""
        v = self.groups["encoder"](x)
        if encoder_only:
            return (v, None)
        aligned = resample_with_jitter(x, v)
        return (v, self.groups["decoder"](x, aligned))
