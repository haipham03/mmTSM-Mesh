"""Datasets: HPRMaskDataset (Stage 1), UNet3DPredDataset / UNet3DPredMotionDataset (Stage 2)."""

import os
import numpy as np
import lmdb
import msgpack
import smplx

import torch
from torch.utils.data import Dataset

from .data_loader_camera_calibration import calibrate_param_to_radar, generate_vertices_in_radar_space, compute_joints_from_vertices
from .dataset_config_clean import save_idx_to_file, load_idx_to_file
from .lmdb_utils import unpack_ndarray, unpack_dict_np

from .m4human_utils import ensure_read_envs, find_temporal_radar_image_lmdb, remove_invalid_entries

gender_info = {
    "P1": 0, "P3": 0, "P4": 0, "P7": 0, "P8": 0, "P10": 0, "P13": 0, "P15": 0,
    "P2": 1, "P5": 1, "P6": 1, "P9": 1, "P11": 1, "P12": 1, "P14": 1, "P16": 1,
    "P17": 1, "P18": 1, "P19": 1, "P20": 1
}

NON_VALID_INDICATOR = [
    [1, 12, 58], [1, 13, 491], [1, 31, 324], [1, 36, 284], [1, 37, 43],
    [5, 43, 551], [5, 43, 552], [5, 47, 136], [5, 47, 140]
]


def _augment(radar, mask, cfg, rng):
    if rng.random() < cfg.get("flip_prob", 0.5):
        radar = radar[..., ::-1].copy()
        mask  = mask[...,  ::-1].copy()

    if rng.random() < cfg.get("translate_prob", 0.5):
        dz = int(rng.integers(-1, 2))
        dy = int(rng.integers(-2, 3))
        dx = int(rng.integers(-2, 3))
        for d, axis in [(dz, -3), (dy, -2), (dx, -1)]:
            radar = np.roll(radar, d, axis)
            mask  = np.roll(mask,  d, axis)
        if dz > 0: radar[..., :dz,  :,  :] = 0; mask[..., :dz,  :,  :] = 0
        if dz < 0: radar[..., dz:,  :,  :] = 0; mask[..., dz:,  :,  :] = 0
        if dy > 0: radar[...,  :, :dy,  :] = 0; mask[...,  :, :dy,  :] = 0
        if dy < 0: radar[...,  :, dy:,  :] = 0; mask[...,  :, dy:,  :] = 0
        if dx > 0: radar[...,  :,  :, :dx] = 0; mask[...,  :,  :, :dx] = 0
        if dx < 0: radar[...,  :,  :, dx:] = 0; mask[...,  :,  :, dx:] = 0

    return radar, mask


def _crop_volume(vol, center_zyx, crop_size):
    cz, cy, cx = center_zyx
    sz, sy, sx = crop_size

    z0s = cz - sz // 2;  z1s = z0s + sz
    y0s = cy - sy // 2;  y1s = y0s + sy
    x0s = cx - sx // 2;  x1s = x0s + sx

    Z, Y, X = vol.shape[-3], vol.shape[-2], vol.shape[-1]
    z0c = max(0, z0s);  z1c = min(Z, z1s)
    y0c = max(0, y0s);  y1c = min(Y, y1s)
    x0c = max(0, x0s);  x1c = min(X, x1s)

    z0d = z0c - z0s;  z1d = z0d + (z1c - z0c)
    y0d = y0c - y0s;  y1d = y0d + (y1c - y0c)
    x0d = x0c - x0s;  x1d = x0d + (x1c - x0c)

    out = np.zeros((*vol.shape[:-3], sz, sy, sx), dtype=vol.dtype)
    out[..., z0d:z1d, y0d:y1d, x0d:x1d] = vol[..., z0c:z1c, y0c:y1c, x0c:x1c]
    return out


class HPRMaskDataset(Dataset):

    def __init__(
        self,
        radar_dir: str,
        gt_dir: str,
        hpr_masks_lmdb: str,
        split: str = "train",
        temporal_window: int = 1,
        radar_shape: tuple = (121, 111, 31),
        protocol_id: str = "p1",
        split_id: str = "s1",
        use_cropping: bool = False,
        crop_size: tuple = (32, 32, 32),
        augment: bool = False,
        aug_cfg: dict = None,
    ):
        assert split in ("train", "val", "test")
        self.split = split
        self.temporal_window = temporal_window
        self.radar_shape = radar_shape
        self.use_cropping = use_cropping
        self.crop_size = tuple(crop_size)
        self.augment = augment
        self.aug_cfg = aug_cfg or {}
        self._rng    = np.random.default_rng()

        self.env_paths = {
            "radar_comp": os.path.join(radar_dir, "radar_comp.lmdb"),
            "indicator":  os.path.join(gt_dir,    "indicator.lmdb"),
        }

        if hpr_masks_lmdb:   # may be None when only exporting predictions
            self.env_paths["hpr_masks"] = hpr_masks_lmdb

        self.lmdb_envs = None
        self._lmdb_owner_pid = None
        self.lmdb_envs, self._lmdb_owner_pid = ensure_read_envs(
            self.lmdb_envs, self.env_paths, self._lmdb_owner_pid
        )

        with self.lmdb_envs["indicator"].begin() as txn:
            self.indicator_list = []
            cursor = txn.cursor()
            for _, value in cursor:
                self.indicator_list.append(msgpack.unpackb(value, raw=False))

        indices_file = os.path.join(gt_dir, "indeces.pkl.gz")
        if not os.path.exists(indices_file):
            save_idx_to_file(self.indicator_list, path=indices_file)
        split_indicator_lists = load_idx_to_file(path=indices_file)
        self.indicator_list = split_indicator_lists[protocol_id][split_id][self.split]

        self.indicator_list = remove_invalid_entries(self.indicator_list, NON_VALID_INDICATOR)
        print(f"[HPRMaskDataset] {self.split}: {len(self.indicator_list)} samples.")

    def __len__(self) -> int:
        return len(self.indicator_list)

    def __getitem__(self, idx: int) -> dict:
        self.lmdb_envs, self._lmdb_owner_pid = ensure_read_envs(
            self.lmdb_envs, self.env_paths, self._lmdb_owner_pid
        )

        indicator = self.indicator_list[idx]
        radar_frames, _ = find_temporal_radar_image_lmdb(
            indicator_list=self.indicator_list,
            lmdb_envs=self.lmdb_envs,
            current_index=idx,
            radar_shape=self.radar_shape,
            T=self.temporal_window,
        )
        radar_image = np.stack(
            [f.transpose(2, 1, 0) for f in radar_frames], axis=0
        )

        mask_bytes = None
        if "hpr_masks" in self.lmdb_envs:
            with self.lmdb_envs["hpr_masks"].begin() as txn:
                mask_bytes = txn.get(str(indicator).encode())
        mask = _decode_hpr_mask(mask_bytes)
        mask = mask[None]

        crop_origin = np.array([0, 0, 0], dtype=np.int32)
        if self.use_cropping:
            iz, iy, ix = np.where(mask[0] > 0)
            if len(iz) > 0:
                cz, cy, cx = int(iz.mean()), int(iy.mean()), int(ix.mean())
            else:
                cz, cy, cx = mask.shape[-3] // 2, mask.shape[-2] // 2, mask.shape[-1] // 2
            sz, sy, sx = self.crop_size
            crop_origin = np.array([cz - sz // 2, cy - sy // 2, cx - sx // 2], dtype=np.int32)
            radar_image = _crop_volume(radar_image, (cz, cy, cx), self.crop_size)
            mask        = _crop_volume(mask,        (cz, cy, cx), self.crop_size)

        if self.augment:
            radar_image, mask = _augment(radar_image, mask, self.aug_cfg, self._rng)

        iz_all, iy_all, ix_all = np.where(mask[0] > 0)
        if len(iz_all) > 0:
            gt_cz = int(iz_all.mean())
            gt_cy = int(iy_all.mean())
            gt_cx = int(ix_all.mean())
        else:
            gt_cz = mask.shape[-3] // 2
            gt_cy = mask.shape[-2] // 2
            gt_cx = mask.shape[-1] // 2
        gt_center = np.array([gt_cz, gt_cy, gt_cx], dtype=np.int32)

        return {
            "rawImage_XYZ": torch.from_numpy(radar_image.astype(np.float32).copy()),
            "hpr_mask":     torch.from_numpy(mask.copy()),
            "crop_origin":  torch.from_numpy(crop_origin),
            "gt_center":    torch.from_numpy(gt_center),
        }


class UNet3DPredDataset(Dataset):

    def __init__(
        self,
        gt_dir: str,
        unet3d_pred_lmdb: str,
        smplx_model_path: str,
        split: str = "train",
        temporal_window: int = 4,
        protocol_id: str = "p3",
        split_id: str = "s3",
        normalize_flag: bool = True,
        point_select: dict = None,
        teacher_clean_pts_lmdb: str = None,
        teacher_n_pts: int = 1024,
    ):
        assert split in ("train", "val", "test")
        self.split           = split
        self.temporal_window = temporal_window
        self.normalize_flag  = normalize_flag

        ps = point_select or {"mode": "topk", "topk": 1024}
        self._ps_mode      = ps.get("mode", "topk")
        self._ps_topk      = ps.get("topk", 1024)
        self._ps_threshold = ps.get("threshold", 0.5)
        assert self._ps_mode in ("topk", "threshold")

        self.env_paths = {
            "unet3d_pred": unet3d_pred_lmdb,
            "params":      os.path.join(gt_dir, "params.lmdb"),
            "calib":       os.path.join(gt_dir, "calib.lmdb"),
            "indicator":   os.path.join(gt_dir, "indicator.lmdb"),
        }
        if teacher_clean_pts_lmdb:
            self.env_paths["teacher_clean_pts"] = teacher_clean_pts_lmdb
        self.use_teacher_clean_pts_cache = bool(teacher_clean_pts_lmdb)
        self.teacher_n_pts = teacher_n_pts

        self.lmdb_envs       = None
        self._lmdb_owner_pid = None
        self.lmdb_envs, self._lmdb_owner_pid = ensure_read_envs(
            self.lmdb_envs, self.env_paths, self._lmdb_owner_pid
        )

        with self.lmdb_envs["indicator"].begin() as txn:
            self.indicator_list = []
            cursor = txn.cursor()
            for _, value in cursor:
                self.indicator_list.append(msgpack.unpackb(value, raw=False))

        indices_file = os.path.join(gt_dir, "indeces.pkl.gz")
        if not os.path.exists(indices_file):
            save_idx_to_file(self.indicator_list, path=indices_file)
        split_indicator_lists = load_idx_to_file(path=indices_file)
        self.indicator_list = split_indicator_lists[protocol_id][split_id][self.split]

        self.indicator_list = remove_invalid_entries(self.indicator_list, NON_VALID_INDICATOR)

        self.smplx_models = {}
        for gender in ("neutral", "male", "female"):
            self.smplx_models[gender] = smplx.create(
                model_path=smplx_model_path, model_type="smplx", gender=gender
            )

        print(f"[UNet3DPredDataset] {self.split}: {len(self.indicator_list)} samples.")

    def __len__(self) -> int:
        return len(self.indicator_list)

    def _select_points(self, pts: np.ndarray) -> np.ndarray:
        if self._ps_mode == "topk":
            return pts[:self._ps_topk]

        mask    = pts[:, 3] > self._ps_threshold
        selected = pts[mask]
        n = len(selected)
        if n >= self._ps_topk:
            return selected[:self._ps_topk]
        pad = np.zeros((self._ps_topk - n, 4), dtype=np.float32)
        return np.concatenate([selected, pad], axis=0)

    def _load_temporal_pred(self, current_index):
        indicator = self.indicator_list[current_index]
        sub_id, action_id, current_frame = indicator

        frames, indicators_used = [], []
        last_pred      = None
        last_indicator = indicator
        expected_frame = current_frame

        for i in range(current_index, -1, -1):
            s, a, f = self.indicator_list[i]
            if s == sub_id and a == action_id and f == expected_frame:
                with self.lmdb_envs["unet3d_pred"].begin() as txn:
                    data = txn.get(str(self.indicator_list[i]).encode())
                if data is not None:
                    pts = unpack_ndarray(data)
                    last_pred = self._select_points(pts)
                last_indicator = self.indicator_list[i]

            if last_pred is not None:
                frames.append(last_pred.copy())
                indicators_used.append(last_indicator)
            expected_frame -= 1
            if len(frames) == self.temporal_window:
                break
            if s != sub_id or a != action_id or f < current_frame - self.temporal_window + 1:
                break

        while len(frames) < self.temporal_window:
            frames.append(last_pred.copy() if last_pred is not None else
                          np.zeros((self._ps_topk, 4), dtype=np.float32))
            indicators_used.append(last_indicator)

        return frames[::-1], indicators_used[::-1]

    def __getitem__(self, idx: int) -> dict:
        self.lmdb_envs, self._lmdb_owner_pid = ensure_read_envs(
            self.lmdb_envs, self.env_paths, self._lmdb_owner_pid
        )

        indicator = self.indicator_list[idx]

        frames, temporal_indicators = self._load_temporal_pred(idx)
        if self.normalize_flag:
            for f in frames:
                f[:, 2] -= 1.5
        radar_points = np.stack(frames, axis=0)

        with self.lmdb_envs["params"].begin() as txn_p, \
             self.lmdb_envs["calib"].begin()  as txn_c:
            parameter   = unpack_dict_np(txn_p.get(str(indicator).encode()))
            calibration = unpack_dict_np(txn_c.get(str(indicator).encode()))

        parameter["gender"] = gender_info[f"P{indicator[0]}"]
        parameter_radar = calibrate_param_to_radar(parameter, calibration)
        if self.normalize_flag:
            parameter_radar["trans"][..., 2] -= 1.5

        radar_coords = generate_vertices_in_radar_space(self.smplx_models, parameter_radar)
        joints_root  = compute_joints_from_vertices(
            self.smplx_models, radar_coords, parameter_radar["gender"]
        )

        params_seq_raw = {}
        with self.lmdb_envs["params"].begin() as txn_p:
            for ind_t in temporal_indicators:
                param_t = unpack_dict_np(txn_p.get(str(ind_t).encode()))
                param_t["gender"] = gender_info[f"P{ind_t[0]}"]
                p_radar_t = calibrate_param_to_radar(param_t, calibration)
                if self.normalize_flag:
                    p_radar_t["trans"][..., 2] -= 1.5
                for k, v in p_radar_t.items():
                    params_seq_raw.setdefault(k, []).append(np.array(v, dtype=np.float32))
        parameters_seq = {k: torch.from_numpy(np.stack(vs, axis=0))
                          for k, vs in params_seq_raw.items()}

        sample = {
            "radar_points":   torch.from_numpy(radar_points.astype(np.float32)),
            "parameter":      {k: torch.from_numpy(np.array(v, dtype=np.float32))
                               for k, v in parameter_radar.items()},
            "parameters_seq": parameters_seq,
            "joints_root":    torch.from_numpy(joints_root.astype(np.float32)),
            "indicator":      indicator,
        }

        if self.use_teacher_clean_pts_cache:
            Np = self.teacher_n_pts
            clean_pts_seq = np.zeros((self.temporal_window, Np, 4), dtype=np.float32)
            with self.lmdb_envs["teacher_clean_pts"].begin() as txn_cp:
                for t_i, ind_t in enumerate(temporal_indicators):
                    raw = txn_cp.get(str(ind_t).encode())
                    if raw is None:
                        continue
                    payload = unpack_dict_np(raw)
                    clean_pts_seq[t_i] = payload["pts"].astype(np.float32)
            sample["teacher_clean_pts"] = torch.from_numpy(clean_pts_seq)

        return sample


def _decode_hpr_mask(mask_bytes, full_shape=(31, 111, 121)) -> np.ndarray:
    if mask_bytes is None:
        return np.zeros(full_shape, dtype=np.float32)
    indices = unpack_ndarray(mask_bytes).astype(np.int32)
    mask = np.zeros(full_shape, dtype=np.float32)
    if len(indices) > 0:
        mask[indices[:, 0], indices[:, 1], indices[:, 2]] = 1.0
    return mask


def _realign_crop_3d(M_src: np.ndarray, src_origin, dst_origin,
                     crop_size) -> np.ndarray:
    C, Cz, Cy, Cx = M_src.shape
    src_z0, src_y0, src_x0 = int(src_origin[0]), int(src_origin[1]), int(src_origin[2])
    dst_z0, dst_y0, dst_x0 = int(dst_origin[0]), int(dst_origin[1]), int(dst_origin[2])

    z0_abs = max(src_z0, dst_z0);    z1_abs = min(src_z0 + Cz, dst_z0 + Cz)
    y0_abs = max(src_y0, dst_y0);    y1_abs = min(src_y0 + Cy, dst_y0 + Cy)
    x0_abs = max(src_x0, dst_x0);    x1_abs = min(src_x0 + Cx, dst_x0 + Cx)

    out = np.zeros_like(M_src)
    if z1_abs <= z0_abs or y1_abs <= y0_abs or x1_abs <= x0_abs:
        return out

    sz0, sz1 = z0_abs - src_z0, z1_abs - src_z0
    sy0, sy1 = y0_abs - src_y0, y1_abs - src_y0
    sx0, sx1 = x0_abs - src_x0, x1_abs - src_x0
    dz0, dz1 = z0_abs - dst_z0, z1_abs - dst_z0
    dy0, dy1 = y0_abs - dst_y0, y1_abs - dst_y0
    dx0, dx1 = x0_abs - dst_x0, x1_abs - dst_x0

    out[:, dz0:dz1, dy0:dy1, dx0:dx1] = M_src[:, sz0:sz1, sy0:sy1, sx0:sx1]
    return out


class UNet3DPredMotionDataset(UNet3DPredDataset):

    def __init__(
        self,
        gt_dir: str,
        unet3d_pred_lmdb: str,
        smplx_model_path: str,
        m_3d_lmdb: str,
        hpr_masks_lmdb: str = None,
        motion_crop=(24, 32, 32),
        flow_gt_lmdb: str = None,
        teacher_clean_pts_lmdb: str = None,
        teacher_n_pts: int = 1024,
        **kwargs,
    ):
        super().__init__(
            gt_dir=gt_dir,
            unet3d_pred_lmdb=unet3d_pred_lmdb,
            smplx_model_path=smplx_model_path,
            teacher_clean_pts_lmdb=teacher_clean_pts_lmdb,
            teacher_n_pts=teacher_n_pts,
            **kwargs,
        )
        self.motion_crop = tuple(motion_crop)
        assert len(self.motion_crop) == 3, "motion_crop must be (Cz, Cy, Cx)"

        self.env_paths["m_3d"] = m_3d_lmdb
        if hpr_masks_lmdb:
            self.env_paths["hpr_masks"] = hpr_masks_lmdb
        if flow_gt_lmdb:
            self.env_paths["flow_gt"] = flow_gt_lmdb
        self.use_flow_cache = bool(flow_gt_lmdb)
        self.lmdb_envs = None
        self._lmdb_owner_pid = None
        self.lmdb_envs, self._lmdb_owner_pid = ensure_read_envs(
            self.lmdb_envs, self.env_paths, self._lmdb_owner_pid
        )

    def __getitem__(self, idx: int) -> dict:
        sample = super().__getitem__(idx)

        self.lmdb_envs, self._lmdb_owner_pid = ensure_read_envs(
            self.lmdb_envs, self.env_paths, self._lmdb_owner_pid
        )

        indicator = self.indicator_list[idx]
        sub_id, action_id, current_frame = indicator

        temporal_indicators, last_indicator, expected_frame = [], indicator, current_frame
        have_any = False
        for i in range(idx, -1, -1):
            s, a, f = self.indicator_list[i]
            if s == sub_id and a == action_id and f == expected_frame:
                last_indicator = self.indicator_list[i]
                have_any = True
            if have_any:
                temporal_indicators.append(last_indicator)
            expected_frame -= 1
            if len(temporal_indicators) == self.temporal_window:
                break
            if s != sub_id or a != action_id or f < current_frame - self.temporal_window + 1:
                break
        while len(temporal_indicators) < self.temporal_window:
            temporal_indicators.append(last_indicator)
        temporal_indicators = temporal_indicators[::-1]

        Cz, Cy, Cx = self.motion_crop
        FULL_Z, FULL_Y, FULL_X = 31, 111, 121

        crops_raw, centers = [], []
        with self.lmdb_envs["m_3d"].begin() as txn_m:
            for ind_t in temporal_indicators:
                raw = txn_m.get(str(ind_t).encode())
                if raw is None:
                    crops_raw.append(np.zeros((2, Cz, Cy, Cx), dtype=np.float32))
                    centers.append(np.array([FULL_Z // 2, FULL_Y // 2, FULL_X // 2],
                                            dtype=np.int32))
                    continue
                payload = unpack_dict_np(raw)
                M_u8 = payload["M"]
                scale = payload["M_scale"].astype(np.float32)
                M = M_u8.astype(np.float32) * (scale[:, None, None, None] / 255.0)
                crops_raw.append(M)
                centers.append(payload["center_zyx"].astype(np.int32))

        center_t = centers[-1]
        cz0_t = int(center_t[0]) - Cz // 2
        cy0_t = int(center_t[1]) - Cy // 2
        cx0_t = int(center_t[2]) - Cx // 2
        dst_origin = (cz0_t, cy0_t, cx0_t)

        aligned = []
        for crop_k, center_k in zip(crops_raw, centers):
            cz0_k = int(center_k[0]) - Cz // 2
            cy0_k = int(center_k[1]) - Cy // 2
            cx0_k = int(center_k[2]) - Cx // 2
            aligned.append(_realign_crop_3d(crop_k, (cz0_k, cy0_k, cx0_k),
                                            dst_origin, self.motion_crop))

        M_t = aligned[-1]
        diffs = [M_t - aligned[-1 - k] for k in range(1, self.temporal_window)]
        motion_D = np.concatenate(diffs, axis=0)

        hpr_mask = None
        if "hpr_masks" in self.lmdb_envs:
            with self.lmdb_envs["hpr_masks"].begin() as txn_h:
                hpr_bytes = txn_h.get(str(indicator).encode())
            hpr_mask = _decode_hpr_mask(hpr_bytes)

        ind_prev = temporal_indicators[-2] if len(temporal_indicators) >= 2 else indicator
        with self.lmdb_envs["params"].begin() as txn_p, \
             self.lmdb_envs["calib"].begin()  as txn_c:
            param_prev = unpack_dict_np(txn_p.get(str(ind_prev).encode()))
            calib_prev = unpack_dict_np(txn_c.get(str(ind_prev).encode()))
        param_prev["gender"] = gender_info[f"P{ind_prev[0]}"]
        param_prev_r = calibrate_param_to_radar(param_prev, calib_prev)
        if self.normalize_flag:
            param_prev_r["trans"][..., 2] -= 1.5

        sample["motion_D"]         = torch.from_numpy(motion_D.astype(np.float32))
        if hpr_mask is not None:
            sample["hpr_mask"]     = torch.from_numpy(hpr_mask)
        sample["crop_origin"]      = torch.tensor([cz0_t, cy0_t, cx0_t], dtype=torch.int32)
        sample["parameters_prev"]  = {k: torch.from_numpy(np.array(v, dtype=np.float32))
                                      for k, v in param_prev_r.items()}

        if self.use_flow_cache:
            Cz_, Cy_, Cx_ = self.motion_crop
            flow_gt   = np.zeros((3, Cz_, Cy_, Cx_), dtype=np.float32)
            flow_mask = np.zeros((1, Cz_, Cy_, Cx_), dtype=np.float32)
            with self.lmdb_envs["flow_gt"].begin() as txn_f:
                raw_f = txn_f.get(str(indicator).encode())
            if raw_f is not None:
                payload = unpack_dict_np(raw_f)
                idx  = payload["idx"].astype(np.int32)
                vals = payload["vals"].astype(np.float32)
                if len(idx) > 0:
                    flow_gt[:, idx[:, 0], idx[:, 1], idx[:, 2]] = vals.T
                    flow_mask[0, idx[:, 0], idx[:, 1], idx[:, 2]] = 1.0
            sample["flow_gt"]   = torch.from_numpy(flow_gt)
            sample["flow_mask"] = torch.from_numpy(flow_mask)

        return sample
