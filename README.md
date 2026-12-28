# A Two-Stage Shape- and Motion-Aware Framework for mmWave-based Human Mesh Recovery

[Hoang Hai Pham](https://github.com/haipham03), Shuntian Zheng, Jiaqi Li, Yu Guan* — University of Warwick
(*corresponding author)

[![arXiv](https://img.shields.io/badge/arXiv-2605.08530-b31b1b.svg)](https://arxiv.org/abs/2605.08530)

Official code for recovering 3D human meshes (SMPL-X) from mmWave radar tensors.

![Overview of the two-stage framework](assets/overview.png)

Radar tensors contain heavy environmental clutter, and each frame observes only part of the body
surface. We treat these as two explicitly supervised sub-problems: a **signal-level separation** stage
that isolates body-related voxels, trained with visibility-derived voxel labels, and a
**structure-level reconstruction** stage that recovers the full body from this partial observation by
jointly modelling per-frame shape and inter-frame motion.

**Results reported in the paper** (M4Human; MVE / MJE / TE in mm, MRE in degrees, lower is better):

| Method | Cross-subject MVE | MJE | MRE | TE | Cross-action MVE | MJE | MRE | TE |
|---|---|---|---|---|---|---|---|---|
| P4Trans | 140.8 | 125.2 | 15.0 | 86.4 | 147.8 | 126.4 | 16.1 | 78.4 |
| RT-Mesh | 135.1 | 120.2 | 14.9 | **86.1** | 143.1 | 122.0 | 15.6 | 76.0 |
| **Ours** | **128.5** | **116.0** | **14.3** | 86.9 | **130.1** | **110.1** | **15.5** | **73.9** |

See the paper for all baselines, the cross-dataset evaluation on MilliFlow and the ablations.

> **Built on M4Human.** This work is based on the
> [M4Human](https://fanjunqiao.github.io/M4Human-site/) dataset, benchmark, and
> codebase.

## Dataset setup (M4Human)

The processed radar dataset (LMDB, ~50 GB) is distributed by the M4Human authors:

- Project page: <https://fanjunqiao.github.io/M4Human-site/>
- Processed download:
  [M4Human release](https://entuedu-my.sharepoint.com/:f:/g/personal/fanj0019_e_ntu_edu_sg/IgCnjZ9_aIjpSa6tin8aDz-FAX46Jv3kf-n1ji-q7LwAC7s?e=SQVigW)

After downloading, point the `paths:` block of `hre.yaml` / `smmr.yaml` at the LMDBs:

```text
<data_root>/
|-- radar/radar_comp.lmdb    # radar tensor — Stage-1 training only
|-- gt/params.lmdb           # SMPL-X parameters
|-- gt/calib.lmdb            # camera/radar calibration
|-- gt/indicator.lmdb        # frame index
```

## Method
- **Stage 1 — HRE** (Human Reflection Extraction): `RoIUNeXt3D` localizes the body in the
  radar reflection volume (RoI head + differentiable crop) and segments it with a 3D UNeXt,
  emitting a body point cloud.
- **Stage 2 — SMMR** (Shape & Motion Mesh Recovery): `PointNet2Motion` — a per-frame
  PointNet++ shape branch and a `MotionUNeXt3D` motion branch on cropped 3D M-difference
  volumes, fused by a transformer — regresses SMPL-X. Trained with an auxiliary scene-flow
  loss on the motion branch and distillation from a clean-SMPL-X-surface teacher (`PointNetJT`).

## Layout
| file | role |
|---|---|
| `hre.py` | Stage-1 model (`RoIUNeXt3D`) |
| `smmr.py` | Stage-2 model (`PointNet2Motion`) + distillation teacher (`PointNetJT`) |
| `losses.py` | scene-flow loss + teacher clean-point generation |
| `train_hre.py` / `hre.yaml` | Stage-1 training |
| `train_smmr.py` / `smmr.yaml` | Stage-2 training — full objective (SMPL-X + flow + distillation) |
| `save_roi_unet3d_pred.py` | Stage-1 → body-point LMDB (feeds Stage 2) |
| `save_m_3d.py` | Stage-1 → motion-volume LMDB (feeds Stage 2) |
| `dataset/` | dataloaders + LMDB/calibration utilities |
| `dataset/hpr_mask_gen.py` | generates the HPR visibility masks (derived supervision, see step 0) |
| `eval_smmr.py` | evaluate a Stage-2 checkpoint (no retraining) |
| `configs/config.yaml` | protocol/split definition — required to build the split index |

## Requirements
Tested with Python 3.12, PyTorch 2.5.1 and CUDA 11.8.

```bash
# install a CUDA build of PyTorch first (https://pytorch.org), then:
pip install -r requirements.txt
pip install --no-build-isolation "git+https://github.com/erikwijmans/Pointnet2_PyTorch.git#subdirectory=pointnet2_ops_lib"
```

`pointnet2_ops` compiles CUDA code, so it needs a CUDA toolkit matching your PyTorch build.
With CUDA 12+, first remove `3.7+PTX;` from `TORCH_CUDA_ARCH_LIST` in its `setup.py` (Kepler support was dropped).

You also need:
- SMPL-X model files, from the [SMPL-X website](https://smpl-x.is.tue.mpg.de) (registration
  required), placed at `models/smplx/SMPLX_{MALE,FEMALE,NEUTRAL}.npz`. They are not
  redistributed here or inside the checkpoint.
- the preprocessed M4Human data (radar / GT LMDBs) — set the paths in the two `.yaml` files

## Evaluate the pretrained checkpoint

### 1. Download

| file | size | what it is |
|---|---|---|
| [`roi_unext3d_2dproj_full_pred.lmdb`](https://drive.google.com/file/d/1xs2GnJbajaca3XDSEywFYJA30KrNoema/view?usp=sharing) | 12.8 GB | Stage-1 output — top-1024 body points per frame |
| [`m_3d_p1.lmdb`](https://drive.google.com/file/d/1CRXJDMSsKEHGei1hpTiS0Jy9b97KbGgB/view?usp=sharing) | 35.2 GB | Stage-1 output — cropped motion volumes |
| [`smmr_p1_s3.pth`](https://drive.google.com/file/d/1FFv9Pg0rqzuYIu1fWZ16Ij6EfCBiDEj5/view?usp=sharing) | 22 MB | Stage-2 (SMMR) checkpoint |


### 2. Point `smmr.yaml` at them

```yaml
paths:
  gt_dir:           /path/to/M4Human_data/gt
  unet3d_pred_lmdb: /path/to/roi_unext3d_2dproj_full_pred.lmdb
  m_3d_lmdb:        /path/to/m_3d_p1.lmdb
  hpr_masks_lmdb:         null   # training-only signals
  flow_gt_lmdb:           null
  teacher_clean_pts_lmdb: null
  smplx_model_path: /path/to/models
  smplx_paths: {male: ..., female: ..., neutral: ...}   # absolute paths
```

### 3. Evaluate

```bash
python eval_smmr.py --config smmr.yaml --checkpoint smmr_p1_s3.pth --split test
```

Results on the cross-action (p1 / s3) test split (132,217 samples):

| | MVE | MJE | MRE | TE |
|---|---|---|---|---|
| Paper | 130.1 mm | 110.1 mm | 15.5 deg | 73.9 mm |
| Files linked above | 130.1 mm | 110.3 mm | 15.5 deg | 73.8 mm |

Notes:
- `dataset.protocol` / `dataset.split` in `smmr.yaml` must stay `p1` / `s3` — the released
  LMDBs cover that split's train+test only.
- On the first run the loaders build the split index (`indeces.pkl.gz`) in `gt_dir` from
  `configs/config.yaml`; this takes a few minutes and is cached afterwards.
- `hpr_masks_lmdb`, `flow_gt_lmdb` and `teacher_clean_pts_lmdb` are training-only signals
  and must be `null` here — evaluation never reads them, so the HPR masks do not need to
  be generated or downloaded just to reproduce these numbers.

## Training (protocol p1 / split s3)
```bash
# 0) Generate HPR visibility masks (Stage-1 supervision).
python dataset/hpr_mask_gen.py --config hre.yaml

# 1) Train Stage 1 (HRE)
python train_hre.py --config hre.yaml

# 2) Export Stage-1 outputs (feeds Stage 2)
python save_roi_unet3d_pred.py --checkpoint experiments/hre/best_model.pth \
       --config hre.yaml --output roi_unext3d_pred.lmdb --splits train val test --topk 1024
python save_m_3d.py --checkpoint experiments/hre/best_model.pth \
       --config hre.yaml --output m_3d.lmdb --splits train val test --motion_crop 24 32 32
# (point smmr.yaml's unet3d_pred_lmdb / m_3d_lmdb at these outputs)

# 3) Train Stage 2 (SMMR) — full objective: SMPL-X + scene-flow + distillation
python train_smmr.py --config smmr.yaml
```


## Acknowledgements

This work builds on the [M4Human](https://fanjunqiao.github.io/M4Human-site/) dataset,
benchmark, and codebase; the dataloaders and calibration utilities in `dataset/` derive
from the M4Human release.

CUDA point-set ops come from
[PointNet++ (PyTorch)](https://github.com/erikwijmans/Pointnet2_PyTorch).

## Citation

```bibtex
@InProceedings{Pham_2027_WACV,
    author    = {Pham, Hoang Hai and Zheng, Shuntian and Li, Jiaqi and Guan, Yu},
    title     = {A Two-Stage Shape- and Motion-Aware Framework for mmWave-based Human Mesh Recovery},
    booktitle = {Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
    month     = {January},
    year      = {2027},
    pages     = {11003-11012}
}
```

If you use the dataset, please also cite M4Human:

```bibtex
@inproceedings{m4human,
  title     = {M4Human: A Large-Scale Multimodal mmWave Radar Benchmark for Human Mesh Reconstruction},
  author    = {Fan, Junqiao and Zhou, Yunjiao and Yang, Yizhuo and Cui, Xinyuan and Zhang, Jiarui and Xie, Lihua and Yang, Jianfei and Lu, Chris Xiaoxuan and Ding, Fangqiang},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {42836--42846},
  year      = {2026}
}
```
