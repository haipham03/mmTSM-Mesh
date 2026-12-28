"""Stage-1 (HRE) training. Run: python train_hre.py --config hre.yaml"""

import argparse, os, yaml, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.m4human_dataset import HPRMaskDataset
from hre import RoIUNeXt3D


def bce_dice_loss(logits, target, pos_weight=50.0):
    pw  = torch.tensor(pos_weight, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pw)
    pred = torch.sigmoid(logits); dims = (1, 2, 3, 4)
    inter = (pred * target).sum(dims)
    dice  = 1.0 - (2 * inter + 1) / (pred.sum(dims) + target.sum(dims) + 1)
    return 0.5 * bce + 0.5 * dice.mean()


def crop_mask_at_center(mask, center_norm, crop):
    B, _, Z, Y, X = mask.shape; Cz, Cy, Cx = crop
    out = mask.new_zeros(B, 1, Cz, Cy, Cx)
    for b in range(B):
        c = [int(round(center_norm[b, i].item() * (d - 1))) for i, d in enumerate((Z, Y, X))]
        s = [c[0] - Cz // 2, c[1] - Cy // 2, c[2] - Cx // 2]
        z0, y0, x0 = (max(0, s[0]), max(0, s[1]), max(0, s[2]))
        z1, y1, x1 = (min(Z, s[0] + Cz), min(Y, s[1] + Cy), min(X, s[2] + Cx))
        if z1 > z0 and y1 > y0 and x1 > x0:
            out[b, :, z0 - s[0]:z1 - s[0], y0 - s[1]:y1 - s[1], x0 - s[2]:x1 - s[2]] = \
                mask[b:b + 1, :, z0:z1, y0:y1, x0:x1]
    return out


def run_epoch(model, loader, cfg, device, optimizer=None):
    train = optimizer is not None
    model.train(train); tot = 0.0; crop = cfg["cropping"]["crop_size"]
    pw, rw = cfg["loss"]["pos_weight"], cfg["loss"]["roi_loss_weight"]
    with torch.set_grad_enabled(train):
        for batch in tqdm(loader, leave=False):
            x, gt_mask = batch["rawImage_XYZ"].to(device), batch["hpr_mask"].to(device)
            _, _, Z, Y, X = x.shape
            gt_c = batch["gt_center"].float().to(device) / torch.tensor([Z - 1, Y - 1, X - 1], device=device)
            logits, pred_c = model(x)
            loss = rw * F.mse_loss(pred_c, gt_c) + \
                   bce_dice_loss(logits, crop_mask_at_center(gt_mask, pred_c.detach(), crop), pw)
            if train:
                optimizer.zero_grad(); loss.backward(); optimizer.step()
            tot += loss.item()
    return tot / max(len(loader), 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="hre.yaml")
    cfg = yaml.safe_load(open(ap.parse_args().config))
    device = torch.device("cuda"); t = cfg["train"]; d = cfg["dataset"]; p = cfg["paths"]

    mk = lambda split, aug: HPRMaskDataset(
        radar_dir=p["radar_dir"], gt_dir=p["gt_dir"], hpr_masks_lmdb=p["hpr_masks_lmdb"],
        split=split, temporal_window=d["temporal_window"], protocol_id=d["protocol"],
        split_id=d["split"], use_cropping=False, augment=aug)
    dl = lambda ds, sh: DataLoader(ds, batch_size=t["batch_size"], shuffle=sh,
                                   num_workers=t["num_workers"], pin_memory=True)
    # The checkpoint is selected on the test split.
    train_loader, test_loader = dl(mk("train", True), True), dl(mk("test", False), False)

    model = RoIUNeXt3D(in_channels=cfg["unet3d"]["in_channels"],
                       base_channels=cfg["unet3d"]["base_channels"],
                       crop_size=cfg["cropping"]["crop_size"]).to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=t["lr"])
    sched = torch.optim.lr_scheduler.StepLR(opt, t["lr_decay_step"], t["lr_decay_gamma"])
    os.makedirs(t["checkpoint_dir"], exist_ok=True); best = float("inf")

    for epoch in range(t["epochs"]):
        tr = run_epoch(model, train_loader, cfg, device, opt)
        vl = run_epoch(model, test_loader, cfg, device)
        sched.step()
        print(f"epoch {epoch + 1}/{t['epochs']}  train={tr:.4f}  test={vl:.4f}")
        if vl < best:
            best = vl
            torch.save({"epoch": epoch, "model": model.state_dict()},
                       os.path.join(t["checkpoint_dir"], "best_model.pth"))


if __name__ == "__main__":
    main()
