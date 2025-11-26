import torch
import torch.nn as nn
import torch.nn.functional as F


def crop_tensor(enc, target):
    _, _, d_t, h_t, w_t = target.shape
    d_e, h_e, w_e = enc.shape[2:]

    d1 = (d_e - d_t) // 2
    h1 = (h_e - h_t) // 2
    w1 = (w_e - w_t) // 2

    return enc[:, :, d1:d1 + d_t, h1:h1 + h_t, w1:w1 + w_t]


class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_c, out_c, 3, padding=1),
            nn.BatchNorm3d(out_c),
            nn.ReLU(inplace=True),

            nn.Conv3d(out_c, out_c, 3, padding=1),
            nn.BatchNorm3d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class GraphBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(channels // reduction, 8)

        self.q = nn.Conv1d(channels, hidden, 1)
        self.k = nn.Conv1d(channels, hidden, 1)
        self.v = nn.Conv1d(channels, channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        b, c, d, h, w = x.shape
        n = d * h * w
        x_flat = x.view(b, c, n)

        q = self.q(x_flat)
        k = self.k(x_flat)
        v = self.v(x_flat)

        attn = torch.bmm(q.transpose(1, 2), k)
        attn = attn / (q.shape[1] ** 0.5)
        attn = F.softmax(attn, dim=-1)

        out = torch.bmm(v, attn.transpose(1, 2))
        out = out.view(b, c, d, h, w)

        return x + self.gamma * out


class UNet3D_GNN(nn.Module):
    def __init__(self, in_channels=1, base_channels=32, out_channels=4):
        super().__init__()

        self.enc1 = DoubleConv(in_channels, base_channels)
        self.enc2 = DoubleConv(base_channels, base_channels * 2)
        self.enc3 = DoubleConv(base_channels * 2, base_channels * 4)

        self.pool = nn.MaxPool3d(2)

        self.bottleneck = DoubleConv(base_channels * 4, base_channels * 8)
        self.graph = GraphBlock(base_channels * 8)

        self.up3 = nn.ConvTranspose3d(base_channels * 8, base_channels * 4, 2, stride=2)
        self.dec3 = DoubleConv(base_channels * 8, base_channels * 4)

        self.up2 = nn.ConvTranspose3d(base_channels * 4, base_channels * 2, 2, stride=2)
        self.dec2 = DoubleConv(base_channels * 4, base_channels * 2)

        self.up1 = nn.ConvTranspose3d(base_channels * 2, base_channels, 2, stride=2)
        self.dec1 = DoubleConv(base_channels * 2, base_channels)

        self.out_conv = nn.Conv3d(base_channels, out_channels, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        b = self.bottleneck(self.pool(e3))
        b = self.graph(b)

        up3 = self.up3(b)
        e3c = crop_tensor(e3, up3)
        d3 = self.dec3(torch.cat([up3, e3c], dim=1))

        up2 = self.up2(d3)
        e2c = crop_tensor(e2, up2)
        d2 = self.dec2(torch.cat([up2, e2c], dim=1))

        up1 = self.up1(d2)
        e1c = crop_tensor(e1, up1)
        d1 = self.dec1(torch.cat([up1, e1c], dim=1))

        out = self.out_conv(d1)
        return out
