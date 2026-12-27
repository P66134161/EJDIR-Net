import torch
from torch import nn

from geometry import resample_with_jitter


class ResBlock(nn.Module):
    """Residual block in the RestoreGAN generator."""

    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return x + self.block(x)


class Generator(nn.Module):
    """Estimate a trajectory and return the corrected patch and its increments."""

    def __init__(self, imsize: tuple[int, int] = (256, 256)):
        super().__init__()
        self.imsize = imsize
        H, W = imsize
        self.conv1 = nn.Sequential(
            nn.ReflectionPad2d(5),
            nn.Conv2d(1, 64, kernel_size=11, stride=1, padding=0),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, 64, kernel_size=7, stride=1, padding=0),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.res_blocks = nn.Sequential(ResBlock(128), ResBlock(128))
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.conv5 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.conv_final = nn.Sequential(
            nn.Conv2d(128, 2, kernel_size=5, stride=1, padding=2), nn.BatchNorm2d(2), nn.Tanh()
        )
        self.feature_h = H // 4
        self.feature_w = W // 4
        self.flatten_dim = 2 * self.feature_h * self.feature_w
        self.fc = nn.Linear(self.flatten_dim, H * 2)

    def forward(self, img_blur):
        x = self.conv1(img_blur)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.res_blocks(x)
        x = self.conv4(x)
        x = self.conv5(x)
        x = self.conv_final(x)
        b = x.shape[0]
        x_flat = x.view(b, -1)
        jitter_vec = self.fc(x_flat)
        curve = jitter_vec.view(b, self.imsize[0], 2)
        img_clear_gen = resample_with_jitter(img_blur, curve)
        return (img_clear_gen, curve)


class Discriminator(nn.Module):
    """Score patches and optionally expose features for the generator loss."""

    def __init__(self, ndf: int = 64, n_layers: int = 3, im_size: int = 256):
        super().__init__()
        self.initial = nn.Sequential(
            nn.Conv2d(1, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        layers = []
        nf_mult = 1
        nf_mult_prev = 1
        for n in range(n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2**n, 8)
            layers.append(
                nn.Sequential(
                    nn.Conv2d(
                        ndf * nf_mult_prev, ndf * nf_mult, kernel_size=4, stride=2, padding=1
                    ),
                    nn.InstanceNorm2d(ndf * nf_mult, affine=True),
                    nn.LeakyReLU(0.2, inplace=True),
                )
            )
        self.model = nn.Sequential(*layers)
        nf_mult_prev = nf_mult
        nf_mult = min(2**n_layers, 8)
        self.conv_final = nn.Sequential(
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=4, stride=1, padding=1),
            nn.InstanceNorm2d(ndf * nf_mult, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(ndf * nf_mult, 1, kernel_size=4, stride=1, padding=1),
        )
        self.flatten = nn.Flatten()
        with torch.no_grad():
            dummy_input = torch.zeros(1, 1, im_size, im_size)
            x0 = self.initial(dummy_input)
            feat = self.model(x0)
            x_end = self.conv_final(feat)
            flat_out = self.flatten(x_end)
            self.dense_input_size = flat_out.shape[1]
        self.fc1 = nn.Linear(self.dense_input_size, 1024)
        self.fc2 = nn.Linear(1024, 1)

    def forward(self, x, return_feature=False):
        x0 = self.initial(x)
        feat = self.model(x0)
        x_end = self.conv_final(feat)
        flat = self.flatten(x_end)
        dense1 = torch.tanh(self.fc1(flat))
        out = self.fc2(dense1)
        if return_feature:
            return (out, feat)
        else:
            return out


class RestoreGAN(nn.Module):
    """Pair the geometric generator with a Wasserstein critic."""

    def __init__(self, device="cuda", imsize=(256, 256)):
        super().__init__()
        self.generator = Generator(imsize=imsize).to(device)
        self.discriminator = Discriminator(ndf=64, n_layers=3, im_size=imsize[0]).to(device)
        self.device = device

    def gradient_penalty(self, real_imgs, fake_imgs):
        """Penalize deviations of the interpolated critic gradient norm from one."""
        batch_size = real_imgs.size(0)
        epsilon = torch.rand(batch_size, 1, 1, 1, device=self.device)
        interpolates = (epsilon * real_imgs + (1 - epsilon) * fake_imgs).requires_grad_(True)
        d_interpolates = self.discriminator(interpolates, return_feature=False)
        fake = torch.ones(d_interpolates.size(), device=self.device, requires_grad=False)
        gradients = torch.autograd.grad(
            outputs=d_interpolates,
            inputs=interpolates,
            grad_outputs=fake,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        gradients = gradients.view(batch_size, -1)
        gradient_norm = torch.sqrt(torch.sum(gradients**2, dim=1) + 1e-12)
        gradient_penalty = ((gradient_norm - 1) ** 2).mean()
        return gradient_penalty

    def discriminator_loss(self, real_scores, fake_scores, gp, lambda_gp=10.0):
        """Return the Wasserstein critic objective with a gradient penalty."""
        loss = torch.mean(fake_scores) - torch.mean(real_scores) + lambda_gp * gp
        return loss
