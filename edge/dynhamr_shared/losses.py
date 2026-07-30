"""Core loss functions for online hand optimization (CPU-only)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .camera import reproject
from .specs import MANO_JOINTS, OP_IGNORE_JOINTS

J_HAND = len(MANO_JOINTS) - 1  # 15 joints excluding root


def gmof(res, sigma):
    """Geman-McClure robust error function."""
    x_squared = res ** 2
    sigma_squared = sigma ** 2
    return (sigma_squared * x_squared) / (sigma_squared + x_squared)


def get_visible_mask(obs_data):
    """Mask of non-inf observations."""
    return torch.logical_not(torch.isinf(obs_data))


# ---- Per-frame losses (no temporal dependency) ----


def joints2d_loss(joints2d_obs, joints2d_pred, mask=None, joints2d_sigma=100.0,
                  normalize_by_scale=True):
    """2D reprojection loss with Geman-McClure robustness.
    :param joints2d_obs: (B, T, 21, 3) observed [x, y, confidence]
    :param joints2d_pred: (B, T, 21, 2) predicted 2D keypoints
    :param mask: (B, T) optional boolean mask
    """
    if mask is not None:
        joints2d_obs = joints2d_obs[mask]
        joints2d_pred = joints2d_pred[mask]

    joints2d_obs_conf = joints2d_obs[..., 2:3]
    if OP_IGNORE_JOINTS is not None:
        joints2d_obs_conf[..., OP_IGNORE_JOINTS, :] = 0.0

    error = joints2d_pred - joints2d_obs[..., :2]

    if normalize_by_scale:
        # error shape: (...N, J, 2), hand_scale shape: (...N, 1, 1)
        valid_obs = joints2d_obs[..., :2]  # (...N, J, 2)
        kp_min = valid_obs.min(dim=-2, keepdim=True)[0]  # (...N, 1, 2)
        kp_max = valid_obs.max(dim=-2, keepdim=True)[0]  # (...N, 1, 2)
        hand_scale = torch.sqrt(((kp_max - kp_min) ** 2).sum(dim=-1, keepdim=True))  # (...N, 1, 1)
        hand_scale = torch.clamp(hand_scale, min=5.0, max=1000.0)
        error = error / hand_scale * 100.0  # broadcasting handles the J dim

    robust_sqr_dist = gmof(error, joints2d_sigma)
    reproj_err = (joints2d_obs_conf ** 2) * robust_sqr_dist
    return torch.mean(reproj_err)


def joints3d_loss(joints3d_obs, joints3d_pred, mask=None):
    """L2 loss on 3D joint positions."""
    vis_mask = get_visible_mask(joints3d_obs)
    if mask is not None:
        B, T, *dims = joints3d_obs.shape
        vis_mask = vis_mask & mask.reshape(B, T, *(1,) * len(dims)).bool()
    loss = (joints3d_obs[vis_mask] - joints3d_pred[vis_mask]) ** 2
    return 0.5 * torch.sum(loss)


def pose_prior_loss(latent_pose_pred, latent_pose_init=None, mask=None):
    """Penalize deviation from initial latent pose estimate."""
    if latent_pose_init is not None:
        loss = (latent_pose_pred - latent_pose_init) ** 2
    else:
        loss = latent_pose_pred ** 2
    if mask is not None:
        loss = loss[mask.bool()]
    return torch.sum(loss)


def shape_prior_loss(betas_pred):
    """L2 prior on shape parameters (isotropic Gaussian)."""
    return torch.sum(betas_pred ** 2)


def depth_constraint_loss(joints3d, cam_R, cam_t, min_depth=0.0, max_depth=999.0):
    """Penalize joints behind camera or too far away."""
    if joints3d.ndim == 3:
        joints3d = joints3d.unsqueeze(0)
    if cam_R.ndim == 3:
        cam_R = cam_R.unsqueeze(0)
    if cam_t.ndim == 2:
        cam_t = cam_t.unsqueeze(0)

    B, T, J, _ = joints3d.shape
    joints_cam = torch.einsum("btij,btjk->btik", cam_R, joints3d.transpose(-1, -2)).transpose(-1, -2)
    joints_cam = joints_cam + cam_t[..., None, :]
    depth = joints_cam[..., 2]

    behind = torch.sum(torch.relu(-depth) ** 2)
    too_close = torch.sum(torch.relu(min_depth - depth) ** 2)
    too_far = torch.sum(torch.relu(depth - max_depth) ** 2)
    return behind * 100.0 + too_close + too_far


# ---- Temporal losses (need at least 2 consecutive frames) ----


def joints3d_smooth_loss(joints3d_pred, mask=None, normalize_by_scale=True):
    """Temporal smoothness: penalize large frame-to-frame joint movement.
    :param joints3d_pred: (B, T, J, 3)
    """
    B, T, *dims = joints3d_pred.shape

    if normalize_by_scale:
        joints_min = joints3d_pred.min(dim=2, keepdim=True)[0]
        joints_max = joints3d_pred.max(dim=2, keepdim=True)[0]
        hand_scale = torch.sqrt(((joints_max - joints_min) ** 2).sum(dim=-1, keepdim=True))
        hand_scale = torch.clamp(hand_scale, min=0.001, max=1.0)
        joints3d_pred = joints3d_pred / hand_scale

    delta = joints3d_pred[:, 1:] - joints3d_pred[:, :-1]
    loss = delta ** 2
    if mask is not None:
        mask = mask.bool()
        mask = mask[:, 1:] & mask[:, :-1]
        loss = loss[mask]

    loss = torch.mean(loss, dim=0)
    return 0.5 * torch.sum(loss)


def camera_smoothness_loss(R1, t1, R2, t2):
    """Smoothness between consecutive camera poses."""
    from .camera import compose_cameras, invert_camera
    from .rotation import rotation_matrix_to_angle_axis
    R12, t12 = compose_cameras(R2, t2, *invert_camera(R1, t1))
    aa12 = rotation_matrix_to_angle_axis(R12)
    return torch.sum(aa12 ** 2) + torch.sum(t12 ** 2)
