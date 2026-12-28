"""Evaluate a pretrained Stage-2 (SMMR) checkpoint. Run: python eval_smmr.py --config smmr.yaml --checkpoint smmr_p1_s3.pth"""

import argparse, os, yaml, torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.m4human_dataset import UNet3DPredMotionDataset
from smmr import PointNet2Motion, batch_rodrigues, strip_smplx


@torch.no_grad()
def compute_metrics(model, batch, device):
    x  = batch["radar_points"].to(device)
    mD = batch["motion_D"].to(device)
    gt = batch["parameter"]
    gt_betas       = gt["betas"][:, :10].to(device)
    gt_pose_body   = gt["pose_body"].to(device)
    gt_root_orient = gt["root_orient"].to(device)
    gt_trans       = gt["trans"].to(device)
    gt_gender      = gt["gender"].to(device)

    pred_betas, pred_pose, pred_orient, pred_trans, pred_gender = model(x, mD)[:5]
    B = x.shape[0]

    te = (torch.norm(pred_trans - gt_trans, dim=-1).mean() * 1000).item()

    R_diff = torch.matmul(batch_rodrigues(pred_pose.reshape(-1, 3)),
                          batch_rodrigues(gt_pose_body.reshape(-1, 3)).transpose(1, 2))
    trace  = R_diff.diagonal(offset=0, dim1=-2, dim2=-1).sum(-1)
    theta  = torch.acos(torch.clamp((trace - 1) / 2, -1 + 1e-6, 1 - 1e-6))
    mre    = torch.rad2deg(theta.view(B, -1).mean()).item()

    pred_verts = model.get_smplx_output(pred_betas, pred_pose, pred_orient, pred_trans, pred_gender)
    gt_verts   = model.get_smplx_output(gt_betas, gt_pose_body, gt_root_orient, gt_trans, gt_gender)
    mve = torch.norm(pred_verts - gt_verts, dim=-1).mean().item()

    pred_j = torch.empty(B, 22, 3, device=device)
    gt_j   = torch.empty(B, 22, 3, device=device)
    is_male = (pred_gender > 0.5).view(-1)
    for sel, layer in ((is_male, model.smplx_layer_male), (~is_male, model.smplx_layer_female)):
        if sel.any():
            J = layer.J_regressor[:22].to(device)
            pred_j[sel] = torch.einsum("jv,bvc->bjc", J, pred_verts[sel])
            gt_j[sel]   = torch.einsum("jv,bvc->bjc", J, gt_verts[sel])
    mje = torch.norm(pred_j - gt_j, dim=-1).mean().item()

    return {"MVE": mve, "MJE": mje, "MRE": mre, "TE": te}


def main():
    ap = argparse.ArgumentParser(description="Evaluate a pretrained Stage-2 (SMMR) checkpoint.")
    ap.add_argument("--config",     default="smmr.yaml")
    ap.add_argument("--checkpoint", required=True, help="Stage-2 checkpoint (.pth)")
    ap.add_argument("--split",      default="test", choices=["train", "val", "test"])
    ap.add_argument("--batch_size", type=int, default=None, help="defaults to train.batch_size")
    ap.add_argument("--num_workers", type=int, default=None, help="defaults to train.num_workers")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    p, d, m, t = cfg["paths"], cfg["dataset"], cfg["model"], cfg["train"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"checkpoint not found: {args.checkpoint}")

    ds = UNet3DPredMotionDataset(
        gt_dir=p["gt_dir"], unet3d_pred_lmdb=p["unet3d_pred_lmdb"], m_3d_lmdb=p["m_3d_lmdb"],
        hpr_masks_lmdb=p.get("hpr_masks_lmdb"), smplx_model_path=p["smplx_model_path"],
        flow_gt_lmdb=None, teacher_clean_pts_lmdb=None,
        split=args.split, temporal_window=m["T"], protocol_id=d["protocol"],
        split_id=d["split"], motion_crop=tuple(d["motion_crop"]),
        point_select=d["point_select"])

    loader = DataLoader(ds, batch_size=args.batch_size or t["batch_size"], shuffle=False,
                        num_workers=args.num_workers if args.num_workers is not None else t["num_workers"],
                        pin_memory=True)

    model = PointNet2Motion(
        p["smplx_paths"], n_points=m["n_points"], T=m["T"], dim=m["dim"], out_dim=m["out_dim"],
        n_heads=m["n_heads"], n_layers=m["n_layers"],
        pn2_npoint1=m["pn2_npoint1"], pn2_radius1=m["pn2_radius1"], pn2_nsample1=m["pn2_nsample1"],
        pn2_npoint2=m["pn2_npoint2"], pn2_radius2=m["pn2_radius2"], pn2_nsample2=m["pn2_nsample2"],
        motion_unet=m["motion_unet"],
        block_frame_to_motion=m.get("block_frame_to_motion", True)).to(device)

    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    state = strip_smplx(ckpt.get("model", ckpt))
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [k for k in missing if not k.startswith("smplx_layer_")]   # built from the SMPL-X .npz files
    if missing or unexpected:
        raise RuntimeError(f"checkpoint does not match the config: missing={missing[:5]} unexpected={unexpected[:5]}")
    if "epoch" in ckpt:    print(f"checkpoint epoch: {ckpt['epoch']}")
    if "best_mve" in ckpt: print(f"checkpoint best_mve: {ckpt['best_mve']:.1f} mm")
    model.eval()

    sums, n = {"MVE": 0.0, "MJE": 0.0, "MRE": 0.0, "TE": 0.0}, 0
    for batch in tqdm(loader, desc=f"eval[{args.split}]", unit="batch"):
        mt = compute_metrics(model, batch, device)
        bs = batch["radar_points"].shape[0]
        for k in sums: sums[k] += mt[k] * bs
        n += bs

    print(f"\n── {args.split} ({n} samples) ─────────────")
    print(f"  MVE = {sums['MVE']/n:7.1f} mm")
    print(f"  MJE = {sums['MJE']/n:7.1f} mm")
    print(f"  MRE = {sums['MRE']/n:7.2f} deg")
    print(f"  TE  = {sums['TE']/n:7.1f} mm")


if __name__ == "__main__":
    main()
