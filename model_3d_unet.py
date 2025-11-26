import torch
import torch.nn as nn

class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_c, out_c, 3, padding=1),
            nn.BatchNorm3d(out_c),
            nn.ReLU(inplace=True),

            nn.Conv3d(out_c, out_c, 3, padding=1),
            nn.BatchNorm3d(out_c),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


def crop_tensor(enc, target):
    _, _, d, h, w = target.shape
    enc_d, enc_h, enc_w = enc.shape[2:]

    d1 = (enc_d - d) // 2
    h1 = (enc_h - h) // 2
    w1 = (enc_w - w) // 2

    return enc[:, :, d1:d1+d, h1:h1+h, w1:w1+w]


class UNet3D(nn.Module):
    def __init__(self):
        super().__init__()

        self.enc1 = DoubleConv(1, 32)
        self.enc2 = DoubleConv(32, 64)
        self.enc3 = DoubleConv(64, 128)

        self.pool = nn.MaxPool3d(2)

        self.bottleneck = DoubleConv(128, 256)

        self.up3 = nn.ConvTranspose3d(256, 128, 2, stride=2)
        self.dec3 = DoubleConv(256, 128)

        self.up2 = nn.ConvTranspose3d(128, 64, 2, stride=2)
        self.dec2 = DoubleConv(128, 64)

        self.up1 = nn.ConvTranspose3d(64, 32, 2, stride=2)
        self.dec1 = DoubleConv(64, 32)

        # 🔧 OUTPUT: 4 CLASSES FOR BRATS
        self.out = nn.Conv3d(32, 4, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        b = self.bottleneck(self.pool(e3))

        up3 = self.up3(b)
        e3 = crop_tensor(e3, up3)
        d3 = self.dec3(torch.cat([up3, e3], dim=1))

        up2 = self.up2(d3)
        e2 = crop_tensor(e2, up2)
        d2 = self.dec2(torch.cat([up2, e2], dim=1))

        up1 = self.up1(d2)
        e1 = crop_tensor(e1, up1)
        d1 = self.dec1(torch.cat([up1, e1], dim=1))

        return self.out(d1)
