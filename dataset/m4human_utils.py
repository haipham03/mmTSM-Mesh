"""LMDB environment handling and radar decompression helpers."""

import os
import copy

import lmdb
import numpy as np

from .lmdb_utils import unpack_ndarray


def decompress_radar(compressed, radar_shape):
    indices = compressed[:, :3].astype(np.int64)
    values = compressed[:, 3]
    radar_image = np.zeros(radar_shape, dtype=values.dtype)
    radar_image[indices[:, 0], indices[:, 1], indices[:, 2]] = values
    return radar_image


def ensure_read_envs(lmdb_envs, env_paths, owner_pid):
    cur_pid = os.getpid()

    if owner_pid != cur_pid or lmdb_envs is None:
        if lmdb_envs:
            for ev in lmdb_envs.values():
                try:
                    ev.close()
                except Exception:
                    pass

        lmdb_envs = {}
        for name, path in env_paths.items():
            subdir_flag = os.path.isdir(path)
            lmdb_envs[name] = lmdb.open(
                path,
                readonly=True,
                lock=False,
                readahead=False,
                max_readers=4096,
                subdir=subdir_flag,
            )
        owner_pid = cur_pid

    return lmdb_envs, owner_pid


def find_temporal_radar_image_lmdb(indicator_list, lmdb_envs, current_index, radar_shape, T=6):
    indicator = indicator_list[current_index]
    sub_id, action_id, current_frame = indicator
    radar_image_selected = []
    indicator_selected = []

    last_image = None
    last_indicator = indicator
    expected_frame = current_frame

    for i in range(current_index, -1, -1):
        s, a, f = indicator_list[i]
        if s == sub_id and a == action_id and f == expected_frame:
            with lmdb_envs["radar_comp"].begin() as txn_comp:
                radar_comp_data = txn_comp.get(str(indicator_list[i]).encode())
            last_image = decompress_radar(unpack_ndarray(radar_comp_data), radar_shape)
            last_indicator = indicator_list[i]

        radar_image_selected.append(copy.deepcopy(last_image))
        indicator_selected.append(last_indicator)
        expected_frame -= 1
        if len(radar_image_selected) == T:
            break
        if s != sub_id or a != action_id or f < current_frame - T + 1:
            break

    while len(radar_image_selected) < T:
        radar_image_selected.append(copy.deepcopy(last_image) if last_image is not None else None)
        indicator_selected.append(last_indicator)

    return radar_image_selected[::-1], indicator_selected[::-1]


def remove_invalid_entries(indicator_list, invalid_indicators):
    invalid = {tuple(c) for c in invalid_indicators}
    valid = [c for c in indicator_list if tuple(c) not in invalid]
    print(f"Kept {len(valid)} / {len(indicator_list)} samples after filtering.")
    return valid
