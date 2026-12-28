"""Export Stage-1 top-K body points to an LMDB consumed by Stage 2."""

import argparse

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.m4human_dataset import HPRMaskDataset
from dataset.lmdb_utils import open_lmdb_env, save_to_lmdb, pack_ndarray
from hre import RoIUNeXt3D

X_LIM = (-3.0,  3.0)
Y_LIM = ( 0.5,  6.0)
Z_LIM = ( 0.0,  3.0)
FULL_VOL_SHAPE = (31, 111, 121)


def voxel_to_world(iz, iy, ix, vol_shape=FULL_VOL_SHAPE):
    sz, sy, sx = vol_shape
    x = X_LIM[0] + np.asarray(ix) / (sx - 1) * (X_LIM[1] - X_LIM[0])
    y = Y_LIM[0] + np.asarray(iy) / (sy - 1) * (Y_LIM[1] - Y_LIM[0])
    z = Z_LIM[0] + np.asarray(iz) / (sz - 1) * (Z_LIM[1] - Z_LIM[0])
    return x, y, z


def _backproject_crop(probs_crop, center_norm, crop_size, full_shape):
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


@torch.no_grad()
def extract_batch(model, x, crop_size, tta):
    if tta:
        logits_o, cn_o = model(x)
        logits_f, cn_f = model(x.flip(-1))
        cn_f_corr       = cn_f.clone()
        cn_f_corr[:, 2] = 1.0 - cn_f[:, 2]
        _, _, Z, Y, X   = x.shape
        full_o = _backproject_crop(torch.sigmoid(logits_o),
                                   cn_o,      crop_size, (Z, Y, X))
        full_f = _backproject_crop(torch.sigmoid(logits_f).flip(-1),
                                   cn_f_corr, crop_size, (Z, Y, X))
        return (full_o + full_f) * 0.5, None
    else:
        logits, pred_cn = model(x)
        return torch.sigmoid(logits), pred_cn


def probs_to_points(probs_np, pred_cn, crop_size, topk):
    flat_idx = np.argpartition(probs_np.ravel(), -topk)[-topk:]
    flat_idx = flat_idx[np.argsort(probs_np.ravel()[flat_idx])[::-1]]
    conf = probs_np.ravel()[flat_idx]

    if pred_cn is None:
        iz, iy, ix = np.unravel_index(flat_idx, probs_np.shape)
    else:
        Z, Y, X    = FULL_VOL_SHAPE
        Cz, Cy, Cx = crop_size
        cz = pred_cn[0] * (Z - 1)
        cy = pred_cn[1] * (Y - 1)
        cx = pred_cn[2] * (X - 1)
        diz, diy, dix = np.unravel_index(flat_idx, probs_np.shape)
        iz = diz + (cz - Cz // 2)
        iy = diy + (cy - Cy // 2)
        ix = dix + (cx - Cx // 2)

    x_w, y_w, z_w = voxel_to_world(iz, iy, ix)
    return np.stack([x_w, y_w, z_w, conf], axis=1).astype(np.float32)


def process_split(model, cfg, split, device, tta, topk, lmdb_env):
    crop_size = cfg["cropping"]["crop_size"]

    ds = HPRMaskDataset(
        radar_dir       = cfg["paths"]["radar_dir"],
        gt_dir          = cfg["paths"]["gt_dir"],
        hpr_masks_lmdb  = cfg["paths"]["hpr_masks_lmdb"],
        split           = split,
        temporal_window = cfg["dataset"]["temporal_window"],
        protocol_id     = cfg["dataset"]["protocol"],
        split_id        = cfg["dataset"]["split"],
        use_cropping    = False,
        augment         = False,
    )

    loader = DataLoader(
        ds,
        batch_size  = cfg["train"]["batch_size"],
        shuffle     = False,
        num_workers = cfg["train"].get("num_workers", 4),
        pin_memory  = True,
    )

    sample_idx = 0
    for batch in tqdm(loader, desc=f"  {split}", unit="batch"):
        x = batch["rawImage_XYZ"].to(device)
        probs_batch, cn_batch = extract_batch(model, x, crop_size, tta)

        B = x.shape[0]
        for b in range(B):
            indicator = ds.indicator_list[sample_idx]
            probs_np  = probs_batch[b, 0].cpu().numpy()
            pred_cn   = cn_batch[b].cpu().numpy() if cn_batch is not None else None

            points = probs_to_points(probs_np, pred_cn, crop_size, topk)
            save_to_lmdb(lmdb_env, str(indicator), pack_ndarray(points))
            sample_idx += 1

    return sample_idx


def main():
    parser = argparse.ArgumentParser(
        description="Save RoIUNeXt3D top-K predictions to LMDB for downstream training.")
    parser.add_argument("--checkpoint", required=True,
                        help="Path to trained RoIUNeXt3D checkpoint (.pth)")
    parser.add_argument("--config",  default="hre.yaml")
    parser.add_argument("--topk",    type=int, default=1024,
                        help="Number of top-confidence voxels to keep per sample")
    parser.add_argument("--splits",  nargs="+", default=["train", "test"],
                        choices=["train", "val", "test"])
    parser.add_argument("--tta",     action="store_true",
                        help="Enable X-flip test-time augmentation")
    parser.add_argument("--output",  default="roi_unet3d_pred.lmdb",
                        help="Output LMDB file path")
    parser.add_argument("--protocol", default=None, help="Override protocol (e.g. 'p1' for full)")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.protocol:
        cfg["dataset"]["protocol"] = args.protocol

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = RoIUNeXt3D(
        in_channels   = cfg["unet3d"]["in_channels"],
        base_channels = cfg["unet3d"]["base_channels"],
        crop_size     = cfg["cropping"]["crop_size"],
    ).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Loaded checkpoint: epoch {ckpt.get('epoch', '?')}")
    print(f"Device: {device}  |  TTA: {args.tta}  |  top-K: {args.topk}")
    print(f"Output: {args.output}\n")

    lmdb_env = open_lmdb_env(args.output, map_size=20 * (1 << 30))

    total = 0
    for split in args.splits:
        print(f"Processing split: {split}")
        n = process_split(model, cfg, split, device, args.tta, args.topk, lmdb_env)
        print(f"  → {n} samples written")
        total += n

    lmdb_env.close()
    print(f"\nDone. {total} samples saved to {args.output}")


if __name__ == "__main__":
    main()
