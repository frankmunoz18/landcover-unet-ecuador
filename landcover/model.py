"""U-Net architecture for land-cover segmentation (originally ``model1.py`` and ``binary_model.py``).

U-Net (Ronneberger et al., 2015) has two halves joined by skip connections:

- Encoder: blocks of two 3x3 convolutions + ReLU followed by 2x2 max-pooling.
  Each block halves the spatial size and doubles the number of filters
  (32 -> 64 -> 128 -> 256 -> 512 -> 1024), capturing context.
- Decoder: transposed convolutions double the spatial size again. The result
  is concatenated with the encoder feature map of the same size (skip
  connection) to recover spatial detail, then refined by two 3x3 convolutions.

All convolutions use ``padding=1``, so the output has the same height and
width as the input. With five pooling steps, the input size must be divisible
by 32 (e.g. 256x256 patches). A final 1x1 convolution gives one channel per class.
"""

import sys

import torch
import torch.nn as nn
from torch.nn.functional import relu


class UNet(nn.Module):
    """U-Net that returns raw scores (logits) of shape ``(N, n_class, H, W)``."""

    def __init__(self, n_class):
        super().__init__()

        # Encoder: two 3x3 convolutions per level, then 2x2 max-pooling (except the last level).
        self.e01 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.e02 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.pool0 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.e11 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.e12 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.e21 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.e22 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.e31 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.e32 = nn.Conv2d(256, 256, kernel_size=3, padding=1)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.e41 = nn.Conv2d(256, 512, kernel_size=3, padding=1)
        self.e42 = nn.Conv2d(512, 512, kernel_size=3, padding=1)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Bottleneck (1/32 of the input size)
        self.e51 = nn.Conv2d(512, 1024, kernel_size=3, padding=1)
        self.e52 = nn.Conv2d(1024, 1024, kernel_size=3, padding=1)

        # Decoder: upsample x2, concatenate the skip connection (doubling the channels), two 3x3 convolutions.
        self.upconv1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.d11 = nn.Conv2d(1024, 512, kernel_size=3, padding=1)
        self.d12 = nn.Conv2d(512, 512, kernel_size=3, padding=1)

        self.upconv2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.d21 = nn.Conv2d(512, 256, kernel_size=3, padding=1)
        self.d22 = nn.Conv2d(256, 256, kernel_size=3, padding=1)

        self.upconv3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.d31 = nn.Conv2d(256, 128, kernel_size=3, padding=1)
        self.d32 = nn.Conv2d(128, 128, kernel_size=3, padding=1)

        self.upconv4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.d41 = nn.Conv2d(128, 64, kernel_size=3, padding=1)
        self.d42 = nn.Conv2d(64, 64, kernel_size=3, padding=1)

        self.upconv5 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.d51 = nn.Conv2d(64, 32, kernel_size=3, padding=1)
        self.d52 = nn.Conv2d(32, 32, kernel_size=3, padding=1)

        # Output layer: one channel per class
        self.outconv = nn.Conv2d(32, n_class, kernel_size=1)

    def forward(self, x):
        # Encoder
        xe01 = relu(self.e01(x))
        xe02 = relu(self.e02(xe01))
        xp0 = self.pool0(xe02)

        xe11 = relu(self.e11(xp0))
        xe12 = relu(self.e12(xe11))
        xp1 = self.pool1(xe12)

        xe21 = relu(self.e21(xp1))
        xe22 = relu(self.e22(xe21))
        xp2 = self.pool2(xe22)

        xe31 = relu(self.e31(xp2))
        xe32 = relu(self.e32(xe31))
        xp3 = self.pool3(xe32)

        xe41 = relu(self.e41(xp3))
        xe42 = relu(self.e42(xe41))
        xp4 = self.pool4(xe42)

        xe51 = relu(self.e51(xp4))
        xe52 = relu(self.e52(xe51))

        # Decoder (torch.cat = skip connection with the encoder level of the same size)
        xu1 = self.upconv1(xe52)
        xu11 = torch.cat([xu1, xe42], dim=1)
        xd11 = relu(self.d11(xu11))
        xd12 = relu(self.d12(xd11))

        xu2 = self.upconv2(xd12)
        xu22 = torch.cat([xu2, xe32], dim=1)
        xd21 = relu(self.d21(xu22))
        xd22 = relu(self.d22(xd21))

        xu3 = self.upconv3(xd22)
        xu33 = torch.cat([xu3, xe22], dim=1)
        xd31 = relu(self.d31(xu33))
        xd32 = relu(self.d32(xd31))

        xu4 = self.upconv4(xd32)
        xu44 = torch.cat([xu4, xe12], dim=1)
        xd41 = relu(self.d41(xu44))
        xd42 = relu(self.d42(xd41))

        xu5 = self.upconv5(xd42)
        xu55 = torch.cat([xu5, xe02], dim=1)
        xd51 = relu(self.d51(xu55))
        xd52 = relu(self.d52(xd51))

        return self.outconv(xd52)


class binary_UNet(UNet):
    """Same U-Net, but the output goes through a sigmoid (per-channel probabilities in 0-1).

    In the experiments the plain :class:`UNet` was used and the sigmoid was
    applied in the training loop instead (see ``binary_train_one_epoch``).
    """

    def forward(self, x):
        return torch.sigmoid(super().forward(x))


def load_saved_model(path, map_location=None):
    """Load a model saved with ``torch.save(model, path)`` (the whole object, not a state_dict).

    The 2024 checkpoints were pickled when these classes lived in
    ``model1.py`` and ``binary_model.py``. Registering those module names as
    aliases lets the old ``.pt`` files load with this layout.
    ``weights_only=False`` is needed from PyTorch 2.6 on, where ``torch.load``
    only accepts plain weights by default. Only load files you trust: they can
    run code when unpickled.
    """
    this_module = sys.modules[__name__]
    sys.modules.setdefault("model1", this_module)
    sys.modules.setdefault("binary_model", this_module)
    return torch.load(path, map_location=map_location, weights_only=False)
