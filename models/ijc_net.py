import torch
import torch.nn.functional as F
from torch import nn

from geometry import resample_with_jitter


class ResidualBlock(nn.Module):
    """Apply an IJC-Net residual unit with a projected skip when needed."""

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)


class IJCNet(nn.Module):
    """Interpolate a coarse trajectory and resample a 512 by 512 patch."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=7, stride=1, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.act1 = nn.PReLU()
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)
        self.act2 = nn.PReLU()
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(128)
        self.act3 = nn.PReLU()
        self.rb1 = ResidualBlock(128, 128)
        self.rb2 = ResidualBlock(128, 128)
        self.rb3 = ResidualBlock(128, 128)
        self.rb4 = ResidualBlock(128, 128)
        self.conv5 = nn.Conv2d(128, 2, 5, padding=2, bias=False)
        self.bn5 = nn.BatchNorm2d(2)
        self.fc = nn.Linear(2 * 128 * 128, 2 * 256)

    def forward(self, x):
        """Return (B, 512, 2) increments and the geometrically corrected image."""
        y = self.act1(self.bn1(self.conv1(x)))
        y = self.act2(self.bn2(self.conv2(y)))
        y = self.act3(self.bn3(self.conv3(y)))
        y = self.rb4(self.rb3(self.rb2(self.rb1(y))))
        y = torch.sigmoid(self.bn5(self.conv5(y))) - 0.5
        coarse = self.fc(y.flatten(1)).reshape(x.size(0), 2, -1)
        curve = F.interpolate(coarse, size=x.size(2), mode="linear", align_corners=True)
        vector = curve.transpose(1, 2)
        return (vector, resample_with_jitter(x, vector))
