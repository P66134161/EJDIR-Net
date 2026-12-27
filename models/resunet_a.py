import torch
import torch.nn.functional as F
from torch import nn


def get_norm(norm: str, num_channels: int):
    """Construct the requested normalization layer for a feature map."""
    norm = norm.lower()
    if norm == "bn":
        return nn.BatchNorm2d(num_channels)
    if norm == "gn":
        g = 32
        while g > 1 and num_channels % g != 0:
            g //= 2
        return nn.GroupNorm(g, num_channels)
    raise ValueError(f"Unsupported norm: {norm}. Use 'bn' or 'gn'.")


class Conv2DN(nn.Module):
    """Apply a convolution followed by normalization."""

    def __init__(self, in_ch, out_ch, k=1, s=1, d=1, norm="bn", bias=False):
        super().__init__()
        padding = 0 if k == 1 else d * (k - 1) // 2
        self.conv = nn.Conv2d(
            in_ch, out_ch, kernel_size=k, stride=s, dilation=d, padding=padding, bias=bias
        )
        self.norm = get_norm(norm, out_ch)

    def forward(self, x):
        return self.norm(self.conv(x))


class ResBlockA(nn.Module):
    """Residual branch with a fixed dilation rate."""

    def __init__(self, ch, k=3, dilation=1, norm="bn"):
        super().__init__()
        padding = dilation * (k - 1) // 2
        self.bn1 = get_norm(norm, ch)
        self.bn2 = get_norm(norm, ch)
        self.conv1 = nn.Conv2d(
            ch, ch, kernel_size=k, stride=1, dilation=dilation, padding=padding, bias=False
        )
        self.conv2 = nn.Conv2d(
            ch, ch, kernel_size=k, stride=1, dilation=dilation, padding=padding, bias=False
        )

    def forward(self, x):
        out = F.relu(self.bn1(x), inplace=True)
        out = self.conv1(out)
        out = F.relu(self.bn2(out), inplace=True)
        out = self.conv2(out)
        return out


class ResBlockAD(nn.Module):
    """Combine parallel dilated branches at a common resolution."""

    def __init__(self, ch, dilations, norm="bn"):
        super().__init__()
        if isinstance(dilations, int):
            dilations = [dilations]
        self.branches = nn.ModuleList(
            [ResBlockA(ch, k=3, dilation=d, norm=norm) for d in dilations]
        )

    def forward(self, x):
        out = self.branches[0](x)
        for i in range(1, len(self.branches)):
            out = out + self.branches[i](x)
        return out + x


class PSPPooling(nn.Module):
    """Pool features at multiple spatial scales and fuse them at the input size."""

    def __init__(self, ch, norm="bn"):
        super().__init__()
        inter = ch // 4
        self.p1 = nn.AdaptiveAvgPool2d(1)
        self.p2 = nn.AdaptiveAvgPool2d(2)
        self.p3 = nn.AdaptiveAvgPool2d(4)
        self.p4 = nn.AdaptiveAvgPool2d(8)
        self.c1 = Conv2DN(ch, inter, k=1, s=1, norm=norm)
        self.c2 = Conv2DN(ch, inter, k=1, s=1, norm=norm)
        self.c3 = Conv2DN(ch, inter, k=1, s=1, norm=norm)
        self.c4 = Conv2DN(ch, inter, k=1, s=1, norm=norm)
        self.fuse = Conv2DN(ch + 4 * inter, ch, k=1, s=1, norm=norm)

    def forward(self, x):
        h, w = x.shape[-2:]
        f1 = F.interpolate(
            F.relu(self.c1(self.p1(x)), inplace=True),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        f2 = F.interpolate(
            F.relu(self.c2(self.p2(x)), inplace=True),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        f3 = F.interpolate(
            F.relu(self.c3(self.p3(x)), inplace=True),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        f4 = F.interpolate(
            F.relu(self.c4(self.p4(x)), inplace=True),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        )
        cat = torch.cat([x, f1, f2, f3, f4], dim=1)
        out = self.fuse(cat)
        return out


class Combine(nn.Module):
    """Fuse decoder and encoder features at the same scale."""

    def __init__(self, ch, norm="bn"):
        super().__init__()
        self.conv = Conv2DN(ch * 2, ch, k=1, s=1, norm=norm)

    def forward(self, input1, input2):
        x = F.relu(input1, inplace=True)
        x = torch.cat([x, input2], dim=1)
        x = self.conv(x)
        return x


class UpSampleBlock(nn.Module):
    """Double the spatial resolution and project to the decoder width."""

    def __init__(self, in_ch, out_ch, norm="bn", mode="nearest"):
        super().__init__()
        self.proj = Conv2DN(in_ch, out_ch, k=1, s=1, norm=norm)
        self.mode = mode

    def forward(self, x):
        x = self.proj(x)
        x = F.interpolate(x, scale_factor=2, mode=self.mode)
        return x


class ResUNetA(nn.Module):
    """Image-only ResUNet-a baseline for grayscale restoration."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        base_filters: int = 32,
        norm: str = "bn",
        use_psp_final: bool = False,
        final_activation: str | None = None,
    ):
        super().__init__()
        f1 = base_filters
        f2 = base_filters * 2
        f3 = base_filters * 4
        f4 = base_filters * 8
        f5 = base_filters * 16
        f6 = base_filters * 32
        self.l1 = Conv2DN(in_ch, f1, k=1, s=1, norm=norm)
        self.l2 = ResBlockAD(f1, [1, 3, 15, 31], norm=norm)
        self.l3 = Conv2DN(f1, f2, k=1, s=2, norm=norm)
        self.l4 = ResBlockAD(f2, [1, 3, 15, 31], norm=norm)
        self.l5 = Conv2DN(f2, f3, k=1, s=2, norm=norm)
        self.l6 = ResBlockAD(f3, [1, 3, 15], norm=norm)
        self.l7 = Conv2DN(f3, f4, k=1, s=2, norm=norm)
        self.l8 = ResBlockAD(f4, [1, 3, 15], norm=norm)
        self.l9 = Conv2DN(f4, f5, k=1, s=2, norm=norm)
        self.l10 = ResBlockAD(f5, [1], norm=norm)
        self.l11 = Conv2DN(f5, f6, k=1, s=2, norm=norm)
        self.l12 = ResBlockAD(f6, [1], norm=norm)
        self.psp_mid = PSPPooling(f6, norm=norm)
        self.up14 = UpSampleBlock(f6, f5, norm=norm)
        self.cb15 = Combine(f5, norm=norm)
        self.rb16 = ResBlockAD(f5, [1], norm=norm)
        self.up17 = UpSampleBlock(f5, f4, norm=norm)
        self.cb18 = Combine(f4, norm=norm)
        self.rb19 = ResBlockAD(f4, [1], norm=norm)
        self.up20 = UpSampleBlock(f4, f3, norm=norm)
        self.cb21 = Combine(f3, norm=norm)
        self.rb22 = ResBlockAD(f3, [1], norm=norm)
        self.up23 = UpSampleBlock(f3, f2, norm=norm)
        self.cb24 = Combine(f2, norm=norm)
        self.rb25 = ResBlockAD(f2, [1], norm=norm)
        self.up26 = UpSampleBlock(f2, f1, norm=norm)
        self.cb27 = Combine(f1, norm=norm)
        self.rb28 = ResBlockAD(f1, [1], norm=norm)
        self.cb29 = Combine(f1, norm=norm)
        self.use_psp_final = use_psp_final
        self.psp_final = PSPPooling(f1, norm=norm) if use_psp_final else None
        self.head = nn.Conv2d(f1, out_ch, kernel_size=1, stride=1, padding=0)
        self.final_activation = final_activation

    def forward(self, x):
        """Return the restored image on the input pixel grid."""
        x1 = self.l1(x)
        x2 = self.l2(x1)
        x3 = self.l3(x2)
        x4 = self.l4(x3)
        x5 = self.l5(x4)
        x6 = self.l6(x5)
        x7 = self.l7(x6)
        x8 = self.l8(x7)
        x9 = self.l9(x8)
        x10 = self.l10(x9)
        x11 = self.l11(x10)
        x12 = self.l12(x11)
        xm = self.psp_mid(x12)
        u14 = self.up14(xm)
        c15 = self.cb15(u14, x10)
        r16 = self.rb16(c15)
        u17 = self.up17(r16)
        c18 = self.cb18(u17, x8)
        r19 = self.rb19(c18)
        u20 = self.up20(r19)
        c21 = self.cb21(u20, x6)
        r22 = self.rb22(c21)
        u23 = self.up23(r22)
        c24 = self.cb24(u23, x4)
        r25 = self.rb25(c24)
        u26 = self.up26(r25)
        c27 = self.cb27(u26, x2)
        r28 = self.rb28(c27)
        c29 = self.cb29(r28, x1)
        if self.use_psp_final:
            c29 = self.psp_final(c29)
        out = self.head(c29)
        if self.final_activation is None:
            return out
        if self.final_activation.lower() == "sigmoid":
            return torch.sigmoid(out)
        if self.final_activation.lower() == "softmax":
            return torch.softmax(out, dim=1)
        raise ValueError(f"Unknown final_activation: {self.final_activation}")
