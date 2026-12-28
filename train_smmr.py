"""Stage-2 (SMMR) training — SMPL-X + scene-flow + distillation. Run: python train_smmr.py --config smmr.yaml"""

import argparse, os, yaml, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.m4human_dataset import UNet3DPredMotionDataset
from smmr import PointNet2Motion, PointNetJT, batch_rodrigues, strip_smplx
from losses import compute_flow_loss, make_clean_points_frame


def rot_mse(pred, gt):
    return ((batch_rodrigues(pred.reshape(-1, 3)) - batch_rodrigues(gt.reshape(-1, 3))) ** 2).mean()


def smplx_loss(preds, gt_betas, gt_pose, gt_orient, gt_trans, gt_gender, w, center=None, gt_center=None):
    betas, pose, orient, trans, gender = preds
    L = (w["betas"]       * F.l1_loss(betas, gt_betas)
       + w["pose_body"]   * rot_mse(pose, gt_pose)
       + w["root_orient"] * rot_mse(orient, gt_orient)
       + w["trans"]       * F.mse_loss(trans, gt_trans)
       + w["gender"]      * F.binary_cross_entropy(gender, gt_gender))
    if center is not None:
        L = L + w["trans"] * F.mse_loss(center, gt_center)
    return L


@torch.no_grad()
def eval_mve(model, loader, device):
    model.eval(); errs = []
    for batch in tqdm(loader, leave=False):
        preds = model(batch["radar_points"].to(device), batch["motion_D"].to(device))[:5]
        gt = batch["parameter"]
        pv = model.get_smplx_output(*preds)
        gv = model.get_smplx_output(gt["betas"][:, :10].to(device), gt["pose_body"].to(device),
                                    gt["root_orient"].to(device), gt["trans"].to(device),
                                    gt["gender"].to(device))
        errs.append(torch.norm(pv - gv, dim=-1).mean().item())
    return sum(errs) / max(len(errs), 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="smmr.yaml")
    cfg = yaml.safe_load(open(ap.parse_args().config))
    device = torch.device("cuda"); t = cfg["train"]; d = cfg["dataset"]; p = cfg["paths"]; m = cfg["model"]
    w = t["loss_weights"]; fl = m["flow_loss"]

    if not p.get("flow_gt_lmdb") and not p.get("hpr_masks_lmdb"):
        raise ValueError(
            "Training needs scene-flow GT: set paths.flow_gt_lmdb to a precomputed "
            "LMDB, or paths.hpr_masks_lmdb so it can be built on the fly. "
            "(Both may be null only for evaluation — see eval_smmr.py.)")

    mk = lambda split: UNet3DPredMotionDataset(
        gt_dir=p["gt_dir"], unet3d_pred_lmdb=p["unet3d_pred_lmdb"], m_3d_lmdb=p["m_3d_lmdb"],
        hpr_masks_lmdb=p.get("hpr_masks_lmdb"), smplx_model_path=p["smplx_model_path"],
        flow_gt_lmdb=p.get("flow_gt_lmdb"), teacher_clean_pts_lmdb=p.get("teacher_clean_pts_lmdb"),
        split=split, temporal_window=m["T"], protocol_id=d["protocol"], split_id=d["split"],
        motion_crop=tuple(d["motion_crop"]), point_select=d["point_select"])
    dl = lambda ds, sh: DataLoader(ds, batch_size=t["batch_size"], shuffle=sh,
                                   num_workers=t["num_workers"], pin_memory=True)
    # The checkpoint is selected on the test split.
    train_loader, test_loader = dl(mk("train"), True), dl(mk("test"), False)

    model = PointNet2Motion(
        p["smplx_paths"], n_points=m["n_points"], T=m["T"], dim=m["dim"], out_dim=m["out_dim"],
        n_heads=m["n_heads"], n_layers=m["n_layers"],
        pn2_npoint1=m["pn2_npoint1"], pn2_radius1=m["pn2_radius1"], pn2_nsample1=m["pn2_nsample1"],
        pn2_npoint2=m["pn2_npoint2"], pn2_radius2=m["pn2_radius2"], pn2_nsample2=m["pn2_nsample2"],
        motion_unet=m["motion_unet"], block_frame_to_motion=m.get("block_frame_to_motion", True)).to(device)

    teacher = PointNetJT(
        p["smplx_paths"], n_points=1024, T=1, dim=m["dim"], out_dim=m["out_dim"],
        n_heads=m["n_heads"], n_layers=m["n_layers"],
        pn2_npoint1=m["pn2_npoint1"], pn2_radius1=m["pn2_radius1"], pn2_nsample1=m["pn2_nsample1"],
        pn2_npoint2=m["pn2_npoint2"], pn2_radius2=m["pn2_radius2"], pn2_nsample2=m["pn2_nsample2"],
    ).to(device) if m.get("distill", True) else None

    params = list(model.parameters()) + (list(teacher.parameters()) if teacher else [])
    opt   = torch.optim.Adam(params, lr=t["lr"], weight_decay=t["l2_lambda"])
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, t["lr_decay_step"], t["lr_decay_gamma"])
    os.makedirs(t["checkpoint_dir"], exist_ok=True); best = float("inf")

    for epoch in range(t["epochs"]):
        model.train()
        if teacher: teacher.train()
        tot = 0.0
        for batch in tqdm(train_loader, leave=False):
            x, mD = batch["radar_points"].to(device), batch["motion_D"].to(device)
            gt = batch["parameter"]
            gt_b, gt_p  = gt["betas"][:, :10].to(device), gt["pose_body"].to(device)
            gt_o, gt_tr = gt["root_orient"].to(device),  gt["trans"].to(device)
            gt_g        = gt["gender"].to(device).view(-1, 1)
            gt_root     = batch["joints_root"][:, 0].to(device)

            betas, pose, orient, trans, gender, center, s_tokens, flow = \
                model(x, mD, return_tokens=True)
            loss = smplx_loss((betas, pose, orient, trans, gender),
                              gt_b, gt_p, gt_o, gt_tr, gt_g, w, center, gt_root)

            cached_flow, cached_mask = batch.get("flow_gt"), batch.get("flow_mask")
            params_t = params_tm1 = hpr = crop_org = None
            if cached_flow is None:
                seq = batch["parameters_seq"]
                params_t   = {k: seq[k][:, -1].to(device) for k in
                              ("betas", "pose_body", "root_orient", "trans", "gender")}
                params_tm1 = {k: v.to(device) for k, v in batch["parameters_prev"].items()}
                hpr, crop_org = batch["hpr_mask"], batch["crop_origin"]
            flow_l, _, _ = compute_flow_loss(
                model, pred_flow=flow, params_t=params_t, params_tm1=params_tm1,
                hpr_mask=hpr, crop_origin=crop_org, crop_size=tuple(d["motion_crop"]),
                device=device, alpha_large=fl["alpha_large"], alpha_small=fl["alpha_small"],
                zeta=fl["zeta"], gt_flow=cached_flow, valid_mask=cached_mask)
            loss = loss + m["flow_loss_weight"] * flow_l

            if teacher is not None:
                seq = batch["parameters_seq"]; T_seq = x.shape[1]
                cached_cp = batch.get("teacher_clean_pts")
                if cached_cp is not None:
                    B = cached_cp.shape[0]
                    cp = cached_cp.to(device).reshape(B * T_seq, 1, cached_cp.shape[2], 4)
                    tb, tp, to_, tt, tg, _, tok = teacher(cp, return_tokens=True)
                    t_tokens = tok.reshape(B, T_seq, -1)
                    sl = slice(T_seq - 1, B * T_seq, T_seq)
                    t_last = (tb[sl], tp[sl], to_[sl], tt[sl], tg[sl])
                else:
                    toks = []
                    for ti in range(T_seq):
                        f = {k: seq[k][:, ti].to(device) for k in
                             ("betas", "pose_body", "root_orient", "trans", "gender")}
                        cp = make_clean_points_frame(model, f["betas"][:, :10], f["pose_body"],
                                                     f["root_orient"], f["trans"], f["gender"],
                                                     1024, device, voxelize=m.get("teacher_voxelize", True))
                        tb, tp, to_, tt, tg, _, tok = teacher(cp, return_tokens=True)
                        toks.append(tok)
                    t_tokens = torch.cat(toks, dim=1)
                    t_last = (tb, tp, to_, tt, tg)
                last = T_seq - 1
                t_loss = smplx_loss(t_last, seq["betas"][:, last, :10].to(device),
                                    seq["pose_body"][:, last].to(device),
                                    seq["root_orient"][:, last].to(device),
                                    seq["trans"][:, last].to(device),
                                    seq["gender"][:, last].to(device).view(-1, 1), w)
                align = F.mse_loss(s_tokens, t_tokens.detach())
                loss = loss + t_loss + m["distill_weight"] * align

            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        sched.step()
        mve = eval_mve(model, test_loader, device)
        print(f"epoch {epoch + 1}/{t['epochs']}  train_loss={tot / len(train_loader):.4f}  test_MVE={mve:.1f}mm")
        if mve < best:
            best = mve
            torch.save({"epoch": epoch, "model": strip_smplx(model.state_dict()),
                        "teacher": strip_smplx(teacher.state_dict()) if teacher else None, "best_mve": best},
                       os.path.join(t["checkpoint_dir"], "best_model.pth"))

if __name__ == "__main__":
    main()
