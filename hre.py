"""Stage-1 (HRE) model: RoIUNeXt3D — RoI localization head, differentiable crop, 3D UNeXt segmentation."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3):
        super().__init__()
        pad = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size, padding=pad, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size, padding=pad, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Proj2DLocalizationHead(nn.Module):

    def __init__(self, in_channels: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32,  3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.fc_xy = nn.Sequential(nn.Linear(128, 64), nn.ReLU(inplace=True), nn.Linear(64, 2), nn.Sigmoid())
        self.fc_yz = nn.Sequential(nn.Linear(128, 64), nn.ReLU(inplace=True), nn.Linear(64, 2), nn.Sigmoid())
        self.fc_zx = nn.Sequential(nn.Linear(128, 64), nn.ReLU(inplace=True), nn.Linear(64, 2), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj_xy = x.max(dim=2).values
        proj_yz = x.max(dim=4).values
        proj_zx = x.max(dim=3).values

        xy = self.fc_xy(self.encoder(proj_xy))
        yz = self.fc_yz(self.encoder(proj_yz))
        zx = self.fc_zx(self.encoder(proj_zx))

        x_pred = (xy[:, 0] + zx[:, 1]) * 0.5
        y_pred = (xy[:, 1] + yz[:, 0]) * 0.5
        z_pred = (yz[:, 1] + zx[:, 0]) * 0.5

        return torch.stack([z_pred, y_pred, x_pred], dim=1)


class DWConv3D(nn.Module):

    def __init__(self, dim: int):
        super().__init__()
        self.dwconv = nn.Conv3d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=True)

    def forward(self, x: torch.Tensor, D: int, H: int, W: int) -> torch.Tensor:
        B, N, C = x.shape
        x = x.transpose(1, 2).reshape(B, C, D, H, W)
        x = self.dwconv(x)
        return x.reshape(B, C, -1).transpose(1, 2)


class shiftmlp3D(nn.Module):
    def __init__(self, in_features: int, hidden_features: int, out_features: int,
                 shift_size: int = 5):
        super().__init__()
        self.shift_size      = shift_size
        self.pad             = shift_size // 2
        self.in_features     = in_features
        self.hidden_features = hidden_features

        self.fc_w = nn.Linear(in_features,     hidden_features)
        self.fc_h = nn.Linear(hidden_features,  hidden_features)
        self.fc_d = nn.Linear(hidden_features,  out_features)
        self.dw_w = DWConv3D(hidden_features)
        self.dw_h = DWConv3D(hidden_features)
        self.dw_d = DWConv3D(out_features)
        self.act  = nn.GELU()

    def _shift(self, x: torch.Tensor, dim: int) -> torch.Tensor:
        sz = x.shape[dim]
        groups = torch.chunk(x, self.shift_size, dim=1)
        shifted = []
        for i, g in enumerate(groups):
            s = i - self.pad
            if s == 0:
                shifted.append(g)
            elif s > 0:
                shifted.append(torch.cat([
                    torch.zeros_like(g.narrow(dim, 0, s)),
                    g.narrow(dim, 0, sz - s),
                ], dim=dim))
            else:
                s = -s
                shifted.append(torch.cat([
                    g.narrow(dim, s, sz - s),
                    torch.zeros_like(g.narrow(dim, 0, s)),
                ], dim=dim))
        return torch.cat(shifted, dim=1)

    def forward(self, x: torch.Tensor, D: int, H: int, W: int) -> torch.Tensor:
        B = x.shape[0]

        x5 = x.transpose(1, 2).reshape(B, self.in_features, D, H, W)
        x  = self._shift(x5, dim=4).flatten(2).transpose(1, 2)
        x  = self.act(self.dw_w(self.fc_w(x), D, H, W))

        x5 = x.transpose(1, 2).reshape(B, self.hidden_features, D, H, W)
        x  = self._shift(x5, dim=3).flatten(2).transpose(1, 2)
        x  = self.act(self.dw_h(self.fc_h(x), D, H, W))

        x5 = x.transpose(1, 2).reshape(B, self.hidden_features, D, H, W)
        x  = self._shift(x5, dim=2).flatten(2).transpose(1, 2)
        x  = self.dw_d(self.fc_d(x), D, H, W)

        return x


class ShiftedBlock3D(nn.Module):

    def __init__(self, dim: int, mlp_ratio: int = 4):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mlp  = shiftmlp3D(dim, dim * mlp_ratio, dim)

    def forward(self, x: torch.Tensor, D: int, H: int, W: int) -> torch.Tensor:
        return x + self.mlp(self.norm(x), D, H, W)


class TokenMLP3D(nn.Module):

    def __init__(self, channels: int, mlp_ratio: int = 4, num_blocks: int = 1):
        super().__init__()
        self.blocks = nn.ModuleList([
            ShiftedBlock3D(channels, mlp_ratio)
            for _ in range(num_blocks)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        for blk in self.blocks:
            tokens = blk(tokens, D, H, W)
        return tokens.transpose(1, 2).reshape(B, C, D, H, W)


class UNeXt3D(nn.Module):

    def __init__(self, in_channels: int = 4, base_channels: int = 32):
        super().__init__()
        B = base_channels

        self.enc1  = ConvBlock(in_channels, B)
        self.pool1 = nn.MaxPool3d(2)
        self.enc2  = ConvBlock(B,     B * 2)
        self.pool2 = nn.MaxPool3d(2)
        self.enc3  = ConvBlock(B * 2, B * 4)
        self.pool3 = nn.MaxPool3d(2)
        self.enc4  = ConvBlock(B * 4, B * 8)

        self.bottleneck = TokenMLP3D(B * 8, num_blocks=2)

        self.up4  = nn.ConvTranspose3d(B * 8, B * 4, kernel_size=2, stride=2)
        self.red4 = nn.Conv3d(B * 8, B * 4, kernel_size=1, bias=False)
        self.dec4 = TokenMLP3D(B * 4)

        self.up3  = nn.ConvTranspose3d(B * 4, B * 2, kernel_size=2, stride=2)
        self.red3 = nn.Conv3d(B * 4, B * 2, kernel_size=1, bias=False)
        self.dec3 = ConvBlock(B * 2, B * 2)

        self.up2  = nn.ConvTranspose3d(B * 2, B, kernel_size=2, stride=2)
        self.red2 = nn.Conv3d(B * 2, B, kernel_size=1, bias=False)
        self.dec2 = ConvBlock(B, B)

        self.head = nn.Conv3d(B, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skip1 = self.enc1(x)
        skip2 = self.enc2(self.pool1(skip1))
        skip3 = self.enc3(self.pool2(skip2))
        e4    = self.enc4(self.pool3(skip3))

        bn = self.bottleneck(e4)

        d4 = F.interpolate(self.up4(bn), size=skip3.shape[2:],
                           mode="trilinear", align_corners=False)
        d4 = self.dec4(self.red4(torch.cat([d4, skip3], dim=1)))

        d3 = F.interpolate(self.up3(d4), size=skip2.shape[2:],
                           mode="trilinear", align_corners=False)
        d3 = self.dec3(self.red3(torch.cat([d3, skip2], dim=1)))

        d2 = F.interpolate(self.up2(d3), size=skip1.shape[2:],
                           mode="trilinear", align_corners=False)
        d2 = self.dec2(self.red2(torch.cat([d2, skip1], dim=1)))

        return self.head(d2)


class RoIUNeXt3D(nn.Module):

    def __init__(self, in_channels: int, base_channels: int, crop_size: list):
        super().__init__()
        self.crop_size = list(crop_size)
        self.loc_head  = Proj2DLocalizationHead(in_channels)
        self.unet      = UNeXt3D(in_channels, base_channels)

    def _crop(self, x: torch.Tensor, center_norm: torch.Tensor) -> torch.Tensor:
        B, T, Z, Y, X = x.shape
        Cz, Cy, Cx = self.crop_size

        cz = center_norm[:, 0] * 2.0 - 1.0
        cy = center_norm[:, 1] * 2.0 - 1.0
        cx = center_norm[:, 2] * 2.0 - 1.0

        off_z = (torch.arange(Cz, device=x.device).float() - Cz // 2) * (2.0 / max(Z - 1, 1))
        off_y = (torch.arange(Cy, device=x.device).float() - Cy // 2) * (2.0 / max(Y - 1, 1))
        off_x = (torch.arange(Cx, device=x.device).float() - Cx // 2) * (2.0 / max(X - 1, 1))

        gz, gy, gx = torch.meshgrid(off_z, off_y, off_x, indexing="ij")

        gz = gz.unsqueeze(0) + cz.view(B, 1, 1, 1)
        gy = gy.unsqueeze(0) + cy.view(B, 1, 1, 1)
        gx = gx.unsqueeze(0) + cx.view(B, 1, 1, 1)

        grid = torch.stack([gx, gy, gz], dim=-1)

        return F.grid_sample(
            x, grid,
            align_corners=True,
            mode="bilinear",
            padding_mode="zeros",
        )

    def forward(self, x: torch.Tensor):
        pred_center_norm = self.loc_head(x)
        x_crop           = self._crop(x, pred_center_norm)
        logits           = self.unet(x_crop)
        return logits, pred_center_norm
