"""Stage-2 (SMMR) models: PointNet2Motion (student) and PointNetJT (clean-surface teacher)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from smplx import SMPLXLayer

from hre import ConvBlock, TokenMLP3D

try:
    from pointnet2_ops.pointnet2_utils import furthest_point_sample as _fps_cuda
    _HAS_FPS_CUDA = True
except ImportError:
    _HAS_FPS_CUDA = False


def _fps(points: torch.Tensor, n_samples: int) -> torch.Tensor:
    B, N, _ = points.shape
    if n_samples >= N:
        return points
    if _HAS_FPS_CUDA and points.is_cuda:
        idx = _fps_cuda(points.contiguous(), n_samples)
        idx = idx.long().unsqueeze(-1).expand(-1, -1, 3)
        return points.gather(1, idx)
    selected  = torch.zeros(B, n_samples, dtype=torch.long, device=points.device)
    distances = torch.full((B, N), float('inf'), device=points.device)
    farthest  = torch.randint(0, N, (B,), device=points.device)
    for i in range(n_samples):
        selected[:, i] = farthest
        centroid  = points[torch.arange(B), farthest].unsqueeze(1)
        dist      = ((points - centroid) ** 2).sum(-1)
        distances = torch.min(distances, dist)
        farthest  = distances.max(-1)[1]
    return points.gather(1, selected.unsqueeze(-1).expand(-1, -1, 3))


def strip_smplx(state_dict):
    """Drop the SMPL-X body-model buffers: they are licensed and are reloaded from the user's own .npz files."""
    return {k: v for k, v in state_dict.items() if not k.startswith("smplx_layer_")}


def batch_rodrigues(theta):
    angle = torch.norm(theta, dim=1, keepdim=True)
    axis  = theta / (angle + 1e-8)
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    zeros = torch.zeros_like(x)
    K = torch.stack([zeros, -z, y, z, zeros, -x, -y, x, zeros], dim=1).reshape(-1, 3, 3)
    I     = torch.eye(3, device=theta.device).unsqueeze(0)
    angle = angle.unsqueeze(-1)
    R     = I + torch.sin(angle) * K + (1 - torch.cos(angle)) * torch.bmm(K, K)
    return R


class PointNet2Enc(nn.Module):

    def __init__(self, n: int = 512, dim: int = 256,
                 npoint1: int = 128, radius1: float = 0.2, nsample1: int = 32,
                 npoint2: int = 32,  radius2: float = 0.4, nsample2: int = 32):
        super().__init__()
        from pointnet2_ops.pointnet2_modules import PointnetSAModule

        self.sa1 = PointnetSAModule(
            npoint=npoint1, radius=radius1, nsample=nsample1,
            mlp=[0, 64, 64, 128], use_xyz=True,
        )
        self.sa2 = PointnetSAModule(
            npoint=npoint2, radius=radius2, nsample=nsample2,
            mlp=[128, 128, 128, 256], use_xyz=True,
        )
        self.sa3 = PointnetSAModule(
            mlp=[256, 256, 512, dim], use_xyz=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, N, _ = x.shape
        xyz = x.reshape(B * T, N, 3).contiguous()

        xyz, features = self.sa1(xyz, None)
        xyz, features = self.sa2(xyz, features)
        _,   features = self.sa3(xyz, features)

        return features.squeeze(-1).reshape(B, T, 1, -1)


class ConcatAgg(nn.Module):
    def __init__(self, T: int = 1, n_scales: int = 3,
                 dim: int = 256, out: int = 1024):
        super().__init__()
        self.fc = nn.Linear(T * n_scales * dim, out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x.flatten(1))


class SMPLXHead(nn.Module):
    def __init__(self, in_dim: int = 1024, dropout: float = 0.0):
        super().__init__()
        self.fc2_betas = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 256), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 10),
        )
        self.fc2_pose_body = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 256), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 63),
        )
        self.fc2_root_orient = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 128), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 3),
        )
        self.fc2_trans = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 128), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 3),
        )
        self.fc2_gender = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 64), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )


class PointNetJT(nn.Module):
    def __init__(self, smplx_model_paths,
                 n_points: int = 512,
                 T: int = 4,
                 dim: int = 256,
                 out_dim: int = 1024,
                 n_heads: int = 4,
                 n_layers: int = 2,
                 dropout: float = 0.0,
                 pn2_npoint1: int = 128, pn2_radius1: float = 0.2, pn2_nsample1: int = 32,
                 pn2_npoint2: int = 32,  pn2_radius2: float = 0.4, pn2_nsample2: int = 32):
        super().__init__()

        self.enc = PointNet2Enc(
            n=n_points, dim=dim,
            npoint1=pn2_npoint1, radius1=pn2_radius1, nsample1=pn2_nsample1,
            npoint2=pn2_npoint2, radius2=pn2_radius2, nsample2=pn2_nsample2,
        )
        n_scales = 1

        self.agg  = ConcatAgg(T=T, n_scales=n_scales, dim=dim, out=out_dim)
        self.head = SMPLXHead(in_dim=out_dim, dropout=dropout)

        self.smplx_layer_male    = SMPLXLayer(model_path=smplx_model_paths['male'],    gender='male',    use_pca=False)
        self.smplx_layer_female  = SMPLXLayer(model_path=smplx_model_paths['female'],  gender='female',  use_pca=False)
        self.smplx_layer_neutral = SMPLXLayer(model_path=smplx_model_paths['neutral'], gender='neutral', use_pca=False)

    def forward(self, x: torch.Tensor, return_tokens: bool = False):
        enc_out = self.enc(x[:, :, :, :3])
        feat = self.agg(enc_out)
        frame_tokens = enc_out.mean(2) if return_tokens else None

        pred_betas       = self.head.fc2_betas(feat)
        pred_pose_body   = self.head.fc2_pose_body(feat)
        pred_root_orient = self.head.fc2_root_orient(feat)
        pred_trans       = self.head.fc2_trans(feat)
        gender_pred      = torch.sigmoid(self.head.fc2_gender(feat))

        if return_tokens:
            return pred_betas, pred_pose_body, pred_root_orient, pred_trans, gender_pred, None, frame_tokens
        return pred_betas, pred_pose_body, pred_root_orient, pred_trans, gender_pred, None

    def get_smplx_output(self, pred_betas, pred_pose_body, pred_root_orient, pred_trans, gender):
        vertices_list = []
        for i in range(gender.shape[0]):
            smplx_layer = (self.smplx_layer_male
                           if gender[i].item() > 0.5
                           else self.smplx_layer_female)

            pred_root_orient_matrix = batch_rodrigues(pred_root_orient[i].unsqueeze(0)).unsqueeze(0)
            pred_pose_body_matrix   = batch_rodrigues(pred_pose_body[i].view(-1, 3)).view(-1, 21, 3, 3)

            output = smplx_layer(
                betas=pred_betas[i].unsqueeze(0),
                body_pose=pred_pose_body_matrix,
                global_orient=pred_root_orient_matrix,
                transl=pred_trans[i].unsqueeze(0),
            )
            vertices_list.append(output.vertices)

        return torch.cat(vertices_list, dim=0) * 1000


class MotionUNeXt3D(nn.Module):

    def __init__(self, in_ch: int = 6, base_ch: int = 32,
                 bottleneck_dim: int = 256, crop=(24, 32, 32)):
        super().__init__()
        B = base_ch
        self.crop = tuple(crop)

        self.enc1  = ConvBlock(in_ch, B)
        self.pool1 = nn.MaxPool3d(2)
        self.enc2  = ConvBlock(B,     B * 2)
        self.pool2 = nn.MaxPool3d(2)
        self.enc3  = ConvBlock(B * 2, B * 4)
        self.pool3 = nn.MaxPool3d(2)
        self.enc4  = ConvBlock(B * 4, B * 8)

        self.bottleneck = TokenMLP3D(B * 8, num_blocks=2)

        bn_ch = B * 8
        self.bn_proj = (nn.Linear(bn_ch, bottleneck_dim)
                        if bn_ch != bottleneck_dim else nn.Identity())

        self.up4  = nn.ConvTranspose3d(B * 8, B * 4, kernel_size=2, stride=2)
        self.red4 = nn.Conv3d(B * 8, B * 4, kernel_size=1, bias=False)
        self.dec4 = TokenMLP3D(B * 4)

        self.up3  = nn.ConvTranspose3d(B * 4, B * 2, kernel_size=2, stride=2)
        self.red3 = nn.Conv3d(B * 4, B * 2, kernel_size=1, bias=False)
        self.dec3 = ConvBlock(B * 2, B * 2)

        self.up2  = nn.ConvTranspose3d(B * 2, B, kernel_size=2, stride=2)
        self.red2 = nn.Conv3d(B * 2, B, kernel_size=1, bias=False)
        self.dec2 = ConvBlock(B, B)

        self.flow_head = nn.Conv3d(B, 3, kernel_size=1)

    def forward(self, D: torch.Tensor):
        skip1 = self.enc1(D)
        skip2 = self.enc2(self.pool1(skip1))
        skip3 = self.enc3(self.pool2(skip2))
        e4    = self.enc4(self.pool3(skip3))

        bn = self.bottleneck(e4)

        motion_vec = bn.mean(dim=(2, 3, 4))
        motion_vec = self.bn_proj(motion_vec)

        d4 = F.interpolate(self.up4(bn), size=skip3.shape[2:],
                           mode="trilinear", align_corners=False)
        d4 = self.dec4(self.red4(torch.cat([d4, skip3], dim=1)))

        d3 = F.interpolate(self.up3(d4), size=skip2.shape[2:],
                           mode="trilinear", align_corners=False)
        d3 = self.dec3(self.red3(torch.cat([d3, skip2], dim=1)))

        d2 = F.interpolate(self.up2(d3), size=skip1.shape[2:],
                           mode="trilinear", align_corners=False)
        d2 = self.dec2(self.red2(torch.cat([d2, skip1], dim=1)))

        flow_pred = self.flow_head(d2)
        return motion_vec, flow_pred


class MotionTransformerAgg(nn.Module):
    def __init__(self, T: int = 4, dim: int = 256, out: int = 1024,
                 n_heads: int = 4, n_layers: int = 2, dropout: float = 0.0,
                 block_frame_to_motion: bool = False):
        super().__init__()
        n_tokens = T + 1
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tokens, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=n_heads, dim_feedforward=dim * 2,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.fc = nn.Linear(dim, out)

        if block_frame_to_motion:
            mask = torch.zeros(n_tokens, n_tokens)
            mask[1:, 0] = float("-inf")
            self.register_buffer("attn_mask", mask, persistent=False)
        else:
            self.attn_mask = None

    def forward(self, x: torch.Tensor, motion_vec: torch.Tensor,
                return_tokens: bool = False):
        B, T, S, D = x.shape
        assert S == 1, "PointNet2Motion expects one token per frame"
        x = x.reshape(B, T, D)
        readout = motion_vec.unsqueeze(1)
        tokens = torch.cat([readout, x], dim=1)
        tokens = tokens + self.pos_embed
        tokens = self.transformer(tokens, mask=self.attn_mask)
        out = self.fc(tokens[:, 0])
        if return_tokens:
            frame_tokens = tokens[:, 1:]
            return out, frame_tokens
        return out


class PointNet2Motion(nn.Module):

    def __init__(self, smplx_model_paths,
                 n_points: int = 512,
                 T: int = 4,
                 dim: int = 256,
                 out_dim: int = 1024,
                 n_heads: int = 4,
                 n_layers: int = 2,
                 dropout: float = 0.0,
                 pn2_npoint1: int = 128, pn2_radius1: float = 0.2, pn2_nsample1: int = 32,
                 pn2_npoint2: int = 32,  pn2_radius2: float = 0.4, pn2_nsample2: int = 32,
                 motion_unet: dict = None,
                 block_frame_to_motion: bool = False):
        super().__init__()

        motion_unet = motion_unet or {}
        motion_base_ch = motion_unet.get("base_ch", 32)
        motion_crop    = tuple(motion_unet.get("crop", [24, 32, 32]))
        motion_in_ch   = motion_unet.get("in_ch", 6)

        self.enc = PointNet2Enc(
            n=n_points, dim=dim,
            npoint1=pn2_npoint1, radius1=pn2_radius1, nsample1=pn2_nsample1,
            npoint2=pn2_npoint2, radius2=pn2_radius2, nsample2=pn2_nsample2,
        )

        self.motion_unet = MotionUNeXt3D(
            in_ch=motion_in_ch, base_ch=motion_base_ch,
            bottleneck_dim=dim, crop=motion_crop,
        )

        self.agg = MotionTransformerAgg(
            T=T, dim=dim, out=out_dim,
            n_heads=n_heads, n_layers=n_layers, dropout=dropout,
            block_frame_to_motion=block_frame_to_motion,
        )

        self.head = SMPLXHead(in_dim=out_dim, dropout=dropout)

        self.smplx_layer_male    = SMPLXLayer(model_path=smplx_model_paths['male'],    gender='male',    use_pca=False)
        self.smplx_layer_female  = SMPLXLayer(model_path=smplx_model_paths['female'],  gender='female',  use_pca=False)
        self.smplx_layer_neutral = SMPLXLayer(model_path=smplx_model_paths['neutral'], gender='neutral', use_pca=False)

    def forward(self, radar_points: torch.Tensor, motion_D: torch.Tensor,
                return_tokens: bool = False):
        frame_feats = self.enc(radar_points[:, :, :, :3])

        motion_vec, flow_pred = self.motion_unet(motion_D)

        if return_tokens:
            feat, frame_tokens = self.agg(frame_feats, motion_vec, return_tokens=True)
        else:
            feat = self.agg(frame_feats, motion_vec)

        pred_betas       = self.head.fc2_betas(feat)
        pred_pose_body   = self.head.fc2_pose_body(feat)
        pred_root_orient = self.head.fc2_root_orient(feat)
        pred_trans       = self.head.fc2_trans(feat)
        gender_pred      = torch.sigmoid(self.head.fc2_gender(feat))

        if return_tokens:
            return (pred_betas, pred_pose_body, pred_root_orient, pred_trans,
                    gender_pred, None, frame_tokens, flow_pred)
        return (pred_betas, pred_pose_body, pred_root_orient, pred_trans,
                gender_pred, None, flow_pred)

    def get_smplx_output(self, pred_betas, pred_pose_body, pred_root_orient,
                         pred_trans, gender):
        vertices_list = []
        for i in range(gender.shape[0]):
            smplx_layer = (self.smplx_layer_male
                           if gender[i].item() > 0.5
                           else self.smplx_layer_female)

            pred_root_orient_matrix = batch_rodrigues(pred_root_orient[i].unsqueeze(0)).unsqueeze(0)
            pred_pose_body_matrix   = batch_rodrigues(pred_pose_body[i].view(-1, 3)).view(-1, 21, 3, 3)

            output = smplx_layer(
                betas=pred_betas[i].unsqueeze(0),
                body_pose=pred_pose_body_matrix,
                global_orient=pred_root_orient_matrix,
                transl=pred_trans[i].unsqueeze(0),
            )
            vertices_list.append(output.vertices)

        return torch.cat(vertices_list, dim=0) * 1000
