"""Export Stage-1 cropped motion volumes (M) to an LMDB consumed by Stage 2."""

import argparse

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.m4human_dataset import HPRMaskDataset
from dataset.lmdb_utils import open_lmdb_env, save_to_lmdb, pack_dict_np
from hre import RoIUNeXt3D

FULL_VOL_SHAPE = (31, 111, 121)


def _backproject_crop(probs_crop: torch.Tensor, center_norm: torch.Tensor,
                      crop_size, full_shape=FULL_VOL_SHAPE) -> torch.Tensor:
    B = probs_crop.shape[0]
    Z, Y, X = full_shape
    Cz, Cy, Cx = crop_size
    out = torch.zeros(B, 1, Z, Y, X, device=probs_crop.device, dtype=probs_crop.dtype)
    for b in range(B):
        cz = int(round(center_norm[b, 0].item() * (Z - 1)))
        cy = int(round(center_norm[b, 1].item() * (Y - 1)))
        cx = int(round(center_norm[b, 2].item() * (X - 1)))
        z0s = cz - Cz // 2;  z1s = z0s + Cz
        y0s = cy - Cy // 2;  y1s = y0s + Cy
        x0s = cx - Cx // 2;  x1s = x0s + Cx
        z0c = max(0, z0s);  z1c = min(Z, z1s)
        y0c = max(0, y0s);  y1c = min(Y, y1s)
        x0c = max(0, x0s);  x1c = min(X, x1s)
        z0d = z0c - z0s;  z1d = z0d + (z1c - z0c)
        y0d = y0c - y0s;  y1d = y0d + (y1c - y0c)
        x0d = x0c - x0s;  x1d = x0d + (x1c - x0c)
        if z1c > z0c and y1c > y0c and x1c > x0c:
            out[b, :, z0c:z1c, y0c:y1c, x0c:x1c] = \
                probs_crop[b, :, z0d:z1d, y0d:y1d, x0d:x1d]
    return out


def _crop_full_3d(M_full: torch.Tensor, centers_zyx: torch.Tensor,
                  crop_size) -> torch.Tensor:
    B, C, Z, Y, X = M_full.shape
    Cz, Cy, Cx = crop_size
    out = torch.zeros(B, C, Cz, Cy, Cx, device=M_full.device, dtype=M_full.dtype)
    for b in range(B):
        cz, cy, cx = int(centers_zyx[b, 0]), int(centers_zyx[b, 1]), int(centers_zyx[b, 2])
        z0s = cz - Cz // 2;  z1s = z0s + Cz
        y0s = cy - Cy // 2;  y1s = y0s + Cy
        x0s = cx - Cx // 2;  x1s = x0s + Cx
        z0c = max(0, z0s);  z1c = min(Z, z1s)
        y0c = max(0, y0s);  y1c = min(Y, y1s)
        x0c = max(0, x0s);  x1c = min(X, x1s)
        z0d = z0c - z0s;  z1d = z0d + (z1c - z0c)
        y0d = y0c - y0s;  y1d = y0d + (y1c - y0c)
        x0d = x0c - x0s;  x1d = x0d + (x1c - x0c)
        if z1c > z0c and y1c > y0c and x1c > x0c:
            out[b, :, z0d:z1d, y0d:y1d, x0d:x1d] = \
                M_full[b, :, z0c:z1c, y0c:y1c, x0c:x1c]
    return out


def _build_model(cfg, device):
    return RoIUNeXt3D(in_channels=cfg["unet3d"]["in_channels"],
                      base_channels=cfg["unet3d"]["base_channels"],
                      crop_size=cfg["cropping"]["crop_size"]).to(device)


@torch.no_grad()
def _forward_batch(model, x: torch.Tensor, tta: bool):
    logits, pred_center_norm = model(x)
    probs = torch.sigmoid(logits)
    if tta:
        logits_f, center_f = model(x.flip(-1))
        probs_f = torch.sigmoid(logits_f).flip(-1)
        probs = (probs + probs_f) * 0.5
        center_f = center_f.clone()
        center_f[:, 2] = 1.0 - center_f[:, 2]
        pred_center_norm = (pred_center_norm + center_f) * 0.5
    return probs, pred_center_norm


def process_split(model, cfg, split: str, device, tta: bool, lmdb_env,
                  motion_crop):
    seg_crop_size = cfg["cropping"]["crop_size"]
    Cz, Cy, Cx    = motion_crop

    ds = HPRMaskDataset(
        radar_dir      = cfg["paths"]["radar_dir"],
        gt_dir         = cfg["paths"]["gt_dir"],
        hpr_masks_lmdb = cfg["paths"]["hpr_masks_lmdb"],
        split          = split,
        temporal_window= cfg["dataset"]["temporal_window"],
        protocol_id    = cfg["dataset"]["protocol"],
        split_id       = cfg["dataset"]["split"],
        use_cropping   = False,
        crop_size      = seg_crop_size,
        augment        = False,
    )

    loader = DataLoader(
        ds,
        batch_size  = cfg["train"]["batch_size"],
        shuffle     = False,
        num_workers = cfg["train"].get("num_workers", 4),
        pin_memory  = True,
    )

    Z, Y, X = FULL_VOL_SHAPE
    sample_idx = 0
    for batch in tqdm(loader, desc=f"  {split}", unit="batch"):
        x = batch["rawImage_XYZ"].to(device)
        probs_crop, pred_center_norm = _forward_batch(model, x, tta)

        conf_full = _backproject_crop(probs_crop, pred_center_norm, seg_crop_size)

        current_frame = x[:, -1]
        conf_full = conf_full[:, 0]

        M_full = torch.stack([current_frame, conf_full], dim=1)

        iz = (pred_center_norm[:, 0] * (Z - 1)).round().clamp(0, Z - 1).to(torch.int32)
        iy = (pred_center_norm[:, 1] * (Y - 1)).round().clamp(0, Y - 1).to(torch.int32)
        ix = (pred_center_norm[:, 2] * (X - 1)).round().clamp(0, X - 1).to(torch.int32)
        centers_zyx = torch.stack([iz, iy, ix], dim=1)

        M_crop = _crop_full_3d(M_full, centers_zyx, motion_crop)

        M_abs_max = M_crop.amax(dim=(2, 3, 4))
        scale = M_abs_max.clamp_min(1e-6)
        M_norm = (M_crop / scale[:, :, None, None, None]).clamp(0, 1)
        M_u8 = (M_norm * 255.0).round().to(torch.uint8)

        M_np     = M_u8.cpu().numpy()
        scale_np = scale.to(torch.float16).cpu().numpy()
        c_np     = centers_zyx.to(torch.int16).cpu().numpy()

        B = M_np.shape[0]
        for b in range(B):
            indicator = ds.indicator_list[sample_idx]
            payload = {
                "M":          M_np[b],
                "M_scale":    scale_np[b],
                "center_zyx": c_np[b],
            }
            save_to_lmdb(lmdb_env, str(indicator), pack_dict_np(payload))
            sample_idx += 1

    return sample_idx


def main():
    parser = argparse.ArgumentParser(
        description="Save per-frame 3D M crops + RoI centres to LMDB.")
    parser.add_argument("--checkpoint", required=True,
                        help="Path to trained RoIUNeXt3D checkpoint (.pth)")
    parser.add_argument("--config",     default="hre.yaml")
    parser.add_argument("--splits",     nargs="+", default=["train", "val", "test"],
                        choices=["train", "val", "test"])
    parser.add_argument("--tta",        action="store_true")
    parser.add_argument("--output",     default="m_3d.lmdb")
    parser.add_argument("--motion_crop", type=int, nargs=3, default=[24, 32, 32],
                        help="(Cz Cy Cx) crop size to save per frame.")
    parser.add_argument("--map_size_gb", type=float, default=40.0,
                        help="LMDB map size in GiB (raise for larger splits).")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = _build_model(cfg, device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    model.eval()
    motion_crop = tuple(args.motion_crop)
    print(f"Loaded checkpoint: epoch {ckpt.get('epoch', '?')}")
    print(f"Device: {device}  |  TTA: {args.tta}  |  motion_crop: {motion_crop}")
    print(f"Output: {args.output}\n")

    map_bytes = int(args.map_size_gb * (1 << 30))
    lmdb_env = open_lmdb_env(args.output, map_size=map_bytes)

    total = 0
    for split in args.splits:
        print(f"Processing split: {split}")
        n = process_split(model, cfg, split, device, args.tta, lmdb_env, motion_crop)
        print(f"  → {n} samples written")
        total += n

    lmdb_env.close()
    print(f"\nDone. {total} samples saved to {args.output}")


if __name__ == "__main__":
    main()
