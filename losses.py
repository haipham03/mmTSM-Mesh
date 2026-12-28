"""Scene-flow GT construction, scene-flow loss, and clean-surface teacher points."""

import torch

from smmr import _fps


# Radar volume bounds in metres (z is centred: the datasets subtract 1.5 m) and shape (Z, Y, X).
_X_LIM = (-3.0, 3.0)
_Y_LIM = (0.5, 6.0)
_Z_LIM = (-1.5, 1.5)
_VOL_SHAPE = (31, 111, 121)


def _world_to_voxel_index(verts_m: torch.Tensor):
    sz, sy, sx = _VOL_SHAPE
    x, y, z = verts_m[..., 0], verts_m[..., 1], verts_m[..., 2]
    ix = ((x - _X_LIM[0]) / (_X_LIM[1] - _X_LIM[0]) * (sx - 1)).floor()
    iy = ((y - _Y_LIM[0]) / (_Y_LIM[1] - _Y_LIM[0]) * (sy - 1)).floor()
    iz = ((z - _Z_LIM[0]) / (_Z_LIM[1] - _Z_LIM[0]) * (sz - 1)).floor()

    in_bounds = (
        (ix >= 0) & (ix < sx) &
        (iy >= 0) & (iy < sy) &
        (iz >= 0) & (iz < sz)
    )
    ix = ix.clamp(0, sx - 1).long()
    iy = iy.clamp(0, sy - 1).long()
    iz = iz.clamp(0, sz - 1).long()
    return torch.stack([iz, iy, ix], dim=-1), in_bounds


@torch.no_grad()
def _build_flow_gt(
    verts_t: torch.Tensor,
    verts_tm1: torch.Tensor,
    hpr_mask: torch.Tensor,
    crop_origin: torch.Tensor,
    crop_size,
):
    B, V, _ = verts_t.shape
    Cz, Cy, Cx = int(crop_size[0]), int(crop_size[1]), int(crop_size[2])
    device = verts_t.device

    dV = verts_t - verts_tm1

    idx, in_bounds = _world_to_voxel_index(verts_t)
    iz, iy, ix = idx[..., 0], idx[..., 1], idx[..., 2]

    batch_ix = torch.arange(B, device=device).unsqueeze(1).expand(-1, V)
    vis = hpr_mask[batch_ix, iz, iy, ix] > 0

    cz0 = crop_origin[:, 0].to(device).unsqueeze(1)
    cy0 = crop_origin[:, 1].to(device).unsqueeze(1)
    cx0 = crop_origin[:, 2].to(device).unsqueeze(1)
    lz = iz - cz0
    ly = iy - cy0
    lx = ix - cx0
    in_crop = (lz >= 0) & (lz < Cz) & \
              (ly >= 0) & (ly < Cy) & \
              (lx >= 0) & (lx < Cx)

    valid = in_bounds & vis & in_crop

    sum_grid = torch.zeros(B, 3, Cz, Cy, Cx, device=device)
    cnt_grid = torch.zeros(B, 1, Cz, Cy, Cx, device=device)

    plane = Cy * Cx
    for b in range(B):
        m = valid[b]
        if not m.any():
            continue
        lz_b = lz[b, m].long()
        ly_b = ly[b, m].long()
        lx_b = lx[b, m].long()
        flat = lz_b * plane + ly_b * Cx + lx_b

        dx = dV[b, m, 0]
        dy = dV[b, m, 1]
        dz = dV[b, m, 2]

        sum_grid[b, 0].view(-1).index_add_(0, flat, dx)
        sum_grid[b, 1].view(-1).index_add_(0, flat, dy)
        sum_grid[b, 2].view(-1).index_add_(0, flat, dz)
        cnt_grid[b, 0].view(-1).index_add_(0, flat,
            torch.ones_like(dx))

    gt = sum_grid / cnt_grid.clamp_min(1.0)
    mask = (cnt_grid > 0).float()
    return gt, mask


def compute_flow_loss(
    model,
    pred_flow: torch.Tensor,
    params_t: dict,
    params_tm1: dict,
    hpr_mask: torch.Tensor,
    crop_origin: torch.Tensor,
    crop_size,
    device,
    alpha_large: float = 1.0,
    alpha_small: float = 1.0,
    zeta: float = 0.0,
    gt_flow: torch.Tensor = None,
    valid_mask: torch.Tensor = None,
):
    if gt_flow is not None and valid_mask is not None:
        gt_flow    = gt_flow.to(device=device, dtype=pred_flow.dtype)
        valid_mask = valid_mask.to(device=device, dtype=pred_flow.dtype)
    else:
        def _fwd(p):
            verts = model.get_smplx_output(
                p["betas"][:, :10].to(device),
                p["pose_body"].to(device),
                p["root_orient"].to(device),
                p["trans"].to(device),
                p["gender"].to(device),
            ) / 1000.0
            return verts

        with torch.no_grad():
            verts_t   = _fwd(params_t)
            verts_tm1 = _fwd(params_tm1)
            gt_flow, valid_mask = _build_flow_gt(
                verts_t, verts_tm1, hpr_mask.to(device),
                crop_origin.to(device), crop_size,
            )

    diff_sq = (pred_flow - gt_flow).pow(2)

    if zeta <= 0.0:
        valid = valid_mask.expand_as(pred_flow)
        mse = (diff_sq * valid).sum() / valid.sum().clamp_min(1.0)
        zero = torch.zeros((), device=device)
        return alpha_large * mse, mse.detach(), zero

    gt_mag = gt_flow.norm(dim=1, keepdim=True)
    large_m = ((gt_mag > zeta).float() * valid_mask).expand_as(pred_flow)
    small_m = ((gt_mag <= zeta).float() * valid_mask).expand_as(pred_flow)

    mse_large = (diff_sq * large_m).sum() / large_m.sum().clamp_min(1.0)
    mse_small = (diff_sq * small_m).sum() / small_m.sum().clamp_min(1.0)
    total = alpha_large * mse_large + alpha_small * mse_small
    return total, mse_large.detach(), mse_small.detach()


def _voxelize_snap(pts: torch.Tensor) -> torch.Tensor:
    sz, sy, sx = _VOL_SHAPE
    x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]

    ix = ((x - _X_LIM[0]) / (_X_LIM[1] - _X_LIM[0]) * (sx - 1)).round().clamp(0, sx - 1).long()
    iy = ((y - _Y_LIM[0]) / (_Y_LIM[1] - _Y_LIM[0]) * (sy - 1)).round().clamp(0, sy - 1).long()
    iz = ((z - _Z_LIM[0]) / (_Z_LIM[1] - _Z_LIM[0]) * (sz - 1)).round().clamp(0, sz - 1).long()

    vox_id = iz * (sy * sx) + iy * sx + ix
    B = vox_id.shape[0]

    unique_xyz = []
    for b in range(B):
        sorted_ids, sort_idx = torch.sort(vox_id[b])
        is_first = torch.cat([
            torch.ones(1, dtype=torch.bool, device=pts.device),
            sorted_ids[1:] != sorted_ids[:-1],
        ])
        first_idx, _ = torch.sort(sort_idx[is_first])
        x_s = _X_LIM[0] + ix[b, first_idx].float() / (sx - 1) * (_X_LIM[1] - _X_LIM[0])
        y_s = _Y_LIM[0] + iy[b, first_idx].float() / (sy - 1) * (_Y_LIM[1] - _Y_LIM[0])
        z_s = _Z_LIM[0] + iz[b, first_idx].float() / (sz - 1) * (_Z_LIM[1] - _Z_LIM[0])
        unique_xyz.append(torch.stack([x_s, y_s, z_s], dim=-1))

    K = max(u.shape[0] for u in unique_xyz)
    out = torch.zeros(B, K, 4, device=pts.device, dtype=pts.dtype)
    for b, u in enumerate(unique_xyz):
        k = u.shape[0]
        out[b, :k, :3] = u
        out[b, :k,  3] = 1.0

    return out


@torch.no_grad()
def make_clean_points_frame(model, betas, pose_body, root_orient, trans, gender,
                             n_pts, device, voxelize: bool = False):
    verts = model.get_smplx_output(betas, pose_body, root_orient, trans, gender)
    verts = verts / 1000.0
    pts   = _fps(verts, n_pts)
    B     = verts.shape[0]
    if voxelize:
        pts = _voxelize_snap(pts)
    else:
        pts = torch.cat([pts, torch.ones(B, n_pts, 1, device=device)], dim=-1)
    return pts.unsqueeze(1)
