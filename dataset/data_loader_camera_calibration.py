"""Vicon → camera → radar calibration transforms."""

import copy

import numpy as np
import torch


def rodrigues(r):
    theta = np.linalg.norm(r)
    if theta < 1e-8:
        return np.eye(3)
    k = r / theta
    K = np.array([
        [0, -k[2], k[1]],
        [k[2], 0, -k[0]],
        [-k[1], k[0], 0]
    ])
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)

def inv_rodrigues(R):
    theta = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if theta < 1e-8:
        return np.zeros(3)
    r = np.array([
        R[2,1] - R[1,2],
        R[0,2] - R[2,0],
        R[1,0] - R[0,1]
    ]) / (2 * np.sin(theta))
    return r * theta

def calibrate_param_to_radar(param, calib):
    R_root = rodrigues(param['root_orient'])
    R_cam = calib['vicon_to_cam_rotmatrix'] @ R_root
    R_radar = np.linalg.inv(calib['radar_to_cam_rotmatrix']) @ R_cam

    T_cam = calib['vicon_to_cam_rotmatrix'] @ (param['joints'][0])  + calib['vicon_to_cam_tvec'] / 1000
    T_radar = np.linalg.inv(calib['radar_to_cam_rotmatrix']) @ (T_cam - calib['radar_to_cam_tvec']) 

    param_radar = copy.deepcopy(param)
    param_radar['root_orient'] = inv_rodrigues(R_radar)
    param_radar['trans'] = T_radar + (param['trans']-param['joints'][0])

    return param_radar


def compute_joints_from_vertices(smplx_models, vertices, gender):
    vertices = torch.tensor(vertices)
    if gender > 0.5:
        gender = 'male'
    else:
       gender = 'female'
    smplx_layer = smplx_models[gender]
    J_regressors = smplx_layer.J_regressor[:22]
    joints = torch.einsum('ij,jc->ic', J_regressors, vertices)/1000
    return joints.numpy()

def generate_vertices_in_radar_space(smplx_models, param):
    gender_value = param.get('gender', 'neutral')
    if gender_value > 0.5:
        gender = 'male'
    else:
       gender = 'female'
    smplx_model = smplx_models[gender]

    output = smplx_model(
        betas=torch.tensor(param['betas'][None], dtype=torch.float32),
        body_pose=torch.tensor(param['pose_body'][None], dtype=torch.float32),
        global_orient=torch.tensor(param['root_orient'][None], dtype=torch.float32),
        transl=torch.tensor(param['trans'][None], dtype=torch.float32)
    )
    vertices = output.vertices.detach().cpu().numpy().squeeze() * 1000
    return vertices
