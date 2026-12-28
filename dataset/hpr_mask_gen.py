"""Generate HPR visibility masks (Stage-1 supervision) into an LMDB."""

import argparse
import logging
import os
import sys
from multiprocessing import Pool

import lmdb
import msgpack
import numpy as np
import torch
import yaml
from scipy.spatial import ConvexHull
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset.lmdb_utils import pack_ndarray, unpack_dict_np

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

SMPLX_BATCH = 512
N_WORKERS   = 20
WRITE_BATCH = 2000
HPR_C       = 200.0


def hidden_point_removal(points: np.ndarray, C: float = HPR_C) -> np.ndarray:
    norms = np.linalg.norm(points, axis=1, keepdims=True)
    R = norms.max() * C
    flipped = points + 2 * (R - norms) * (points / (norms + 1e-8))
    cloud = np.vstack([flipped, [0.0, 0.0, 0.0]])
    hull = ConvexHull(cloud)
    visible = sorted(set(hull.vertices) - {len(cloud) - 1})
    return np.array(visible, dtype=np.int64)


def _pc3d_to_tensor_idx(pts):
    Nx, Ny, Nz = 121, 111, 31
    xmin, xmax = -3.0, 3.0
    ymin, ymax =  0.5, 6.0
    zmin, zmax =  0.0, 3.0
    ix = np.clip(np.floor((pts[:, 0] - xmin) / (xmax - xmin) * (Nx - 1)).astype(np.int64), 0, Nx - 1)
    iy = np.clip(np.floor((pts[:, 1] - ymin) / (ymax - ymin) * (Ny - 1)).astype(np.int64), 0, Ny - 1)
    iz = np.clip(np.floor((pts[:, 2] - zmin) / (zmax - zmin) * (Nz - 1)).astype(np.int64), 0, Nz - 1)
    return ix, iy, iz


def make_hpr_mask(vertices_m: np.ndarray, C: float = HPR_C) -> np.ndarray:
    try:
        vis_idx = hidden_point_removal(vertices_m, C=C)
    except Exception:
        vis_idx = np.arange(len(vertices_m), dtype=np.int64)

    vis_pts = vertices_m[vis_idx]
    ix, iy, iz = _pc3d_to_tensor_idx(vis_pts)
    mask = np.zeros((31, 111, 121), dtype=np.uint8)
    mask[iz, iy, ix] = 1
    return mask


def _worker(vertices_m_and_key):
    vertices_m, key = vertices_m_and_key
    try:
        mask = make_hpr_mask(vertices_m)
        iz, iy, ix = np.where(mask)
        indices = np.stack([iz, iy, ix], axis=1).astype(np.uint8)
        return key, pack_ndarray(indices), None
    except Exception as e:
        return key, None, str(e)


def _rodrigues(r):
    theta = np.linalg.norm(r)
    if theta < 1e-8:
        return np.eye(3)
    k = r / theta
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)

def _inv_rodrigues(R):
    theta = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if theta < 1e-8:
        return np.zeros(3)
    r = np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]]) / (2 * np.sin(theta))
    return r * theta

def _calibrate_to_radar(param, calib):
    import copy
    R_root  = _rodrigues(param['root_orient'])
    R_cam   = calib['vicon_to_cam_rotmatrix'] @ R_root
    R_radar = np.linalg.inv(calib['radar_to_cam_rotmatrix']) @ R_cam

    T_cam   = calib['vicon_to_cam_rotmatrix'] @ param['joints'][0] + calib['vicon_to_cam_tvec'] / 1000
    T_radar = np.linalg.inv(calib['radar_to_cam_rotmatrix']) @ (T_cam - calib['radar_to_cam_tvec'])

    p = copy.deepcopy(param)
    p['root_orient'] = _inv_rodrigues(R_radar)
    p['trans']       = T_radar + (param['trans'] - param['joints'][0])
    return p


def build_hpr_mask_lmdb(
    gt_dir: str,
    smplx_model_path: str,
    output_lmdb: str,
    smplx_batch: int = SMPLX_BATCH,
    n_workers: int   = N_WORKERS,
    write_batch: int = WRITE_BATCH,
) -> None:
    import smplx as smplx_lib

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s  |  SMPL-X batch: %d  |  HPR workers: %d",
                device, smplx_batch, n_workers)

    smplx_models = {
        g: smplx_lib.create(model_path=smplx_model_path, model_type="smplx", gender=g).to(device)
        for g in ("neutral", "male", "female")
    }
    for m in smplx_models.values():
        m.eval()

    def _open_ro(name):
        return lmdb.open(os.path.join(gt_dir, name), readonly=True,
                         lock=False, subdir=False, max_readers=4096)

    logger.info("Reading all LMDB entries into RAM …")
    indicators, params_list, calibs_list = [], [], []

    env_ind = _open_ro("indicator.lmdb")
    env_par = _open_ro("params.lmdb")
    env_cal = _open_ro("calib.lmdb")

    with env_ind.begin() as ti, env_par.begin() as tp, env_cal.begin() as tc:
        for raw_key, raw_val in tqdm(ti.cursor(), desc="Reading LMDB", unit="entry"):
            ind = msgpack.unpackb(raw_val, raw=False)
            pb  = tp.get(raw_key)
            cb  = tc.get(raw_key)
            if pb is None or cb is None:
                continue
            indicators.append(ind)
            params_list.append(unpack_dict_np(pb))
            calibs_list.append(unpack_dict_np(cb))

    env_ind.close(); env_par.close(); env_cal.close()
    N = len(indicators)
    logger.info("Loaded %d entries. Calibrating to radar frame …", N)

    radar_params = []
    for param, calib in zip(params_list, calibs_list):
        try:
            radar_params.append(_calibrate_to_radar(param, calib))
        except Exception as e:
            radar_params.append(None)

    logger.info("Running GPU SMPL-X + HPR streaming (batch=%d, workers=%d) …",
                smplx_batch, n_workers)

    from collections import defaultdict
    gender_groups = defaultdict(list)
    for i, rp in enumerate(radar_params):
        if rp is None:
            continue
        g_val = rp.get("gender", 0)
        g_str = "male" if g_val > 0.5 else "female"
        gender_groups[g_str].append(i)

    os.makedirs(os.path.dirname(os.path.abspath(output_lmdb)) or ".", exist_ok=True)
    env_out = lmdb.open(output_lmdb, map_size=1 << 40, subdir=False, max_readers=4096)

    n_ok = n_fail = 0
    write_buf = {}

    total_batches = sum(
        (len(idxs) + smplx_batch - 1) // smplx_batch
        for idxs in gender_groups.values()
    )

    with Pool(processes=n_workers) as pool, torch.no_grad():
        pbar = tqdm(total=N, desc="SMPL-X+HPR", unit="sample")
        for gender, idxs in gender_groups.items():
            model = smplx_models[gender]
            for start in range(0, len(idxs), smplx_batch):
                batch_idxs = idxs[start: start + smplx_batch]
                rps = [radar_params[i] for i in batch_idxs]
                B = len(batch_idxs)

                betas      = torch.tensor(np.stack([r['betas'][:10] for r in rps]), dtype=torch.float32, device=device)
                body_pose  = torch.tensor(np.stack([r['pose_body']   for r in rps]), dtype=torch.float32, device=device)
                global_ori = torch.tensor(np.stack([r['root_orient'] for r in rps]), dtype=torch.float32, device=device)
                transl     = torch.tensor(np.stack([r['trans']       for r in rps]), dtype=torch.float32, device=device)
                zeros3     = torch.zeros(B,  3, device=device)
                zeros6     = torch.zeros(B,  6, device=device)
                zeros10    = torch.zeros(B, 10, device=device)

                out = model(betas=betas, body_pose=body_pose,
                            global_orient=global_ori, transl=transl,
                            jaw_pose=zeros3, leye_pose=zeros3, reye_pose=zeros3,
                            left_hand_pose=zeros6, right_hand_pose=zeros6,
                            expression=zeros10)
                verts_m = out.vertices.detach().cpu().numpy()

                tasks = [(verts_m[j], str(indicators[batch_idxs[j]])) for j in range(B)]
                for key, packed, err in pool.imap_unordered(_worker, tasks, chunksize=16):
                    if err:
                        n_fail += 1
                    else:
                        write_buf[key] = packed
                        n_ok += 1
                        if len(write_buf) >= write_batch:
                            with env_out.begin(write=True) as txn:
                                for k, v in write_buf.items():
                                    txn.put(k.encode(), v)
                            write_buf.clear()
                pbar.update(B)
        pbar.close()

    if write_buf:
        with env_out.begin(write=True) as txn:
            for k, v in write_buf.items():
                txn.put(k.encode(), v)

    env_out.close()
    logger.info("Done. %d masks written, %d failures → %s", n_ok, n_fail, output_lmdb)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate HPR voxel masks (fast).")
    parser.add_argument("--gt_dir",  default=None)
    parser.add_argument("--output",  default=None)
    parser.add_argument("--config",  default="hre.yaml")
    parser.add_argument("--smplx_batch", type=int, default=SMPLX_BATCH,
                        help=f"SMPL-X GPU batch size (default {SMPLX_BATCH})")
    parser.add_argument("--workers", type=int, default=N_WORKERS,
                        help=f"HPR worker processes (default {N_WORKERS})")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    gt_dir      = args.gt_dir or cfg["paths"]["gt_dir"]
    output_lmdb = args.output or cfg["paths"]["hpr_masks_lmdb"]

    build_hpr_mask_lmdb(
        gt_dir=gt_dir,
        smplx_model_path=cfg["paths"]["smplx_models"],
        output_lmdb=output_lmdb,
        smplx_batch=args.smplx_batch,
        n_workers=args.workers,
    )


if __name__ == "__main__":
    main()
