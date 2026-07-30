"""Biomechanical constraint loss for hand joints (CPU-only).

Based on Hand-BMC-pytorch: https://github.com/MengHao666/Hand-BMC-pytorch
"""
import os
import numpy as np
import torch
import torch.nn.functional as torch_f

SNAP_PARENT = [
    0,  0,  1,  2,  3,  0,  5,  6,  7,  0,
    9, 10, 11,  0, 13, 14, 15,  0, 17, 18, 19,
]

# Bone index groups for the 20 bones
ID_ROOT_bone = np.array([0, 4, 8, 12, 16])
ID_PIP_bone  = np.array([1, 5, 9, 13, 17])
ID_DIP_bone  = np.array([2, 6, 10, 14, 18])
ID_TIP_bone  = np.array([3, 7, 11, 15, 19])


def _two_norm(a):
    return torch.norm(a, dim=-1)


def _one_norm(a):
    return torch.norm(a, dim=-1, p=1)


def _normalize(vec):
    return torch_f.normalize(vec, p=2, dim=-1)


def _inner_product(x1, x2):
    return torch.sum(x1 * x2, dim=-1)


def _cross_product(x1, x2):
    return torch.cross(x1, x2, dim=-1)


def _angle_between(v1, v2):
    eps = 1e-7
    cos = torch_f.cosine_similarity(v1, v2, dim=-1).clamp(-1 + eps, 1 - eps)
    return torch.acos(cos)


def _interval_loss(value, vmin, vmax):
    """Penalize values outside [vmin, vmax]."""
    batch_size = value.shape[0]
    vmin = vmin.to(value.device).repeat(batch_size, 1)
    vmax = vmax.to(value.device).repeat(batch_size, 1)
    loss1 = torch.max(vmin - value, torch.zeros_like(value))
    loss2 = torch.max(value - vmax, torch.zeros_like(value))
    return (loss1 + loss2).sum() / (batch_size * value.shape[1])


def _axangle2mat(axis, angle):
    """Rotation matrix from axis-angle, batched (B, M, ...)."""
    B, M = axis.shape[0], axis.shape[1]
    normed_axis = _normalize(axis)
    x, y, z = normed_axis[..., 0], normed_axis[..., 1], normed_axis[..., 2]
    c = torch.cos(angle)
    s = torch.sin(angle)
    C = 1 - c

    xs, ys, zs = x * s, y * s, z * s
    xC, yC, zC = x * C, y * C, z * C
    xyC, yzC, zxC = x * yC, y * zC, z * xC

    TMP = torch.stack([
        x * xC + c,  xyC - zs,   zxC + ys,
        xyC + zs,    y * yC + c,  yzC - xs,
        zxC - ys,    yzC + xs,   z * zC + c,
    ], dim=-1)
    return TMP.reshape(B, M, 3, 3)


def _calculate_joint_angle_loss(thetas, hulls):
    """Penalize joint angles outside convex hulls."""
    loss = torch.tensor(0.0, device=thetas.device)
    for i in range(15):
        hull = hulls[i].to(thetas.device)
        theta = thetas[:, i]
        hull = torch.cat((hull, hull[0].unsqueeze(0)), dim=0)

        v = (hull[1:] - hull[:-1]).unsqueeze(0)
        w = -hull[:-1].unsqueeze(0) + theta.unsqueeze(1).repeat(1, hull[:-1].shape[0], 1)

        cross_2d = w[:, :, 0] * v[:, :, 1] - w[:, :, 1] * v[:, :, 0]
        is_outside = torch.sum(cross_2d < 1e-6, dim=-1) != (hull.shape[0] - 1)

        if not torch.sum(is_outside):
            sub_loss = torch.tensor(0.0, device=thetas.device)
        else:
            outside_theta = theta[is_outside]
            outside_theta = outside_theta.unsqueeze(1).repeat(1, hull[:-1].shape[0], 1)
            w_outside = -hull[:-1].unsqueeze(0) + outside_theta
            t = torch.clamp(
                _inner_product(w_outside, v) / (_two_norm(v) ** 2), min=0, max=1
            ).unsqueeze(2)
            p = hull[:-1] + t * v
            D = (_one_norm(torch.cos(outside_theta) - torch.cos(p)) +
                 _one_norm(torch.sin(outside_theta) - torch.sin(p)))
            sub_loss = torch.sum(torch.min(D, dim=-1)[0])
        loss += sub_loss

    return loss / (15 * thetas.shape[0])


class BMCLoss:
    """Biomechanical constraint loss: bone lengths, root curvatures, joint angles.

    Expects BMC parameter files in `bmc_dir`:
        bone_len_max.npy, bone_len_min.npy, curvatures_max.npy,
        curvatures_min.npy, PHI_max.npy, PHI_min.npy, CONVEX_HULLS.npy
    """

    def __init__(self, bmc_dir, lambda_bl=0.0, lambda_rb=0.0, lambda_a=0.0):
        self.lambda_bl = lambda_bl
        self.lambda_rb = lambda_rb
        self.lambda_a = lambda_a
        self._loaded = False
        self.bmc_dir = bmc_dir

        # Lazy load: only read files when a lambda is non-zero
        self.bl_max = self.bl_min = None
        self.rb_curvatures_max = self.rb_curvatures_min = None
        self.rb_PHI_max = self.rb_PHI_min = None
        self.joint_angle_limit = None
        self._ensure_loaded()

    def _ensure_loaded(self):
        need = (self.lambda_bl > 1e-6 or self.lambda_rb > 1e-6 or
                self.lambda_a > 1e-6)
        if not need or self._loaded:
            return
        bmc_dir = self.bmc_dir
        self.bl_max = torch.from_numpy(
            np.load(os.path.join(bmc_dir, "bone_len_max.npy"))).float()
        self.bl_min = torch.from_numpy(
            np.load(os.path.join(bmc_dir, "bone_len_min.npy"))).float()
        self.rb_curvatures_max = torch.from_numpy(
            np.load(os.path.join(bmc_dir, "curvatures_max.npy"))).float()
        self.rb_curvatures_min = torch.from_numpy(
            np.load(os.path.join(bmc_dir, "curvatures_min.npy"))).float()
        self.rb_PHI_max = torch.from_numpy(
            np.load(os.path.join(bmc_dir, "PHI_max.npy"))).float()
        self.rb_PHI_min = torch.from_numpy(
            np.load(os.path.join(bmc_dir, "PHI_min.npy"))).float()

        joint_angle_limit = np.load(
            os.path.join(bmc_dir, "CONVEX_HULLS.npy"), allow_pickle=True)
        self.joint_angle_limit = [
            torch.from_numpy(joint_angle_limit[i]).float()
            for i in range(len(joint_angle_limit))
        ]
        self._loaded = True

    def compute_loss(self, joints, valid_mask=None):
        """
        :param joints: (B, 21, 3) or (N, 21, 3) 3D joint positions
        :param valid_mask: (B,) optional boolean mask
        :returns total_loss, loss_dict
        """
        if valid_mask is not None:
            joints = joints[valid_mask]

        batch_size = joints.shape[0]
        device = joints.device

        loss_dict = {
            "bmc_bl": torch.tensor(0.0, device=device),
            "bmc_rb": torch.tensor(0.0, device=device),
            "bmc_a": torch.tensor(0.0, device=device),
        }

        if self.lambda_bl < 1e-6 and self.lambda_rb < 1e-6 and self.lambda_a < 1e-6:
            return torch.tensor(0.0, device=device), loss_dict

        ALL_bones = torch.stack([
            joints[:, i, :] - joints[:, SNAP_PARENT[i], :]
            for i in range(21)
        ], dim=1)[:, 1:]  # (B, 20, 3)

        ROOT_bones = ALL_bones[:, ID_ROOT_bone]
        PIP_bones  = ALL_bones[:, ID_PIP_bone]
        DIP_bones  = ALL_bones[:, ID_DIP_bone]
        TIP_bones  = ALL_bones[:, ID_TIP_bone]

        ALL_Z_axis = _normalize(ALL_bones)
        PIP_Z_axis = ALL_Z_axis[:, ID_ROOT_bone]
        DIP_Z_axis = ALL_Z_axis[:, ID_PIP_bone]
        TIP_Z_axis = ALL_Z_axis[:, ID_DIP_bone]

        normals = _normalize(_cross_product(ROOT_bones[:, 1:], ROOT_bones[:, :-1]))

        # Bone length loss
        if self.lambda_bl > 0:
            bls = _two_norm(ALL_bones)
            bl_loss = _interval_loss(bls, self.bl_min, self.bl_max)
            loss_dict["bmc_bl"] = bl_loss

        # Root bone curvature loss
        if self.lambda_rb > 0:
            edge_normals = torch.zeros_like(ROOT_bones, device=device)
            edge_normals[:, [0, 4]] = normals[:, [0, 3]]
            edge_normals[:, 1:4] = _normalize(normals[:, 1:4] + normals[:, :3])

            curvatures = (
                _inner_product(edge_normals[:, 1:] - edge_normals[:, :4],
                               ROOT_bones[:, 1:] - ROOT_bones[:, :4]) /
                (_two_norm(ROOT_bones[:, 1:] - ROOT_bones[:, :4]) ** 2)
            )
            PHI = _angle_between(ROOT_bones[:, :4], ROOT_bones[:, 1:])

            rb_loss = (
                _interval_loss(curvatures, self.rb_curvatures_min, self.rb_curvatures_max) +
                _interval_loss(PHI, self.rb_PHI_min, self.rb_PHI_max)
            )
            loss_dict["bmc_rb"] = rb_loss

        # Joint angle limit loss
        if self.lambda_a > 0:
            PIP_X_axis = torch.zeros([batch_size, 5, 3], device=device)
            PIP_X_axis[:, [0, 1, 4], :] = -normals[:, [0, 1, 3]]
            PIP_X_axis[:, 2:4] = -_normalize(normals[:, 2:4] + normals[:, 1:3])
            PIP_Y_axis = _normalize(_cross_product(PIP_Z_axis, PIP_X_axis))

            PIP_bones_xz = PIP_bones - _inner_product(PIP_bones, PIP_Y_axis).unsqueeze(2) * PIP_Y_axis
            PIP_theta_flexion = _angle_between(PIP_bones_xz, PIP_Z_axis)
            PIP_theta_abduction = _angle_between(PIP_bones_xz, PIP_bones)
            tmp = _inner_product(PIP_bones, PIP_X_axis)
            PIP_theta_flexion = torch.where(tmp < 1e-6, -PIP_theta_flexion, PIP_theta_flexion)
            tmp = torch.sum(PIP_bones * PIP_Y_axis, dim=-1)
            PIP_theta_abduction = torch.where(tmp < 1e-6, -PIP_theta_abduction, PIP_theta_abduction)

            temp_axis = _normalize(_cross_product(PIP_Z_axis, PIP_bones))
            temp_alpha = _angle_between(PIP_Z_axis, PIP_bones)
            temp_R = _axangle2mat(axis=temp_axis, angle=temp_alpha)

            DIP_X_axis = torch.matmul(temp_R, PIP_X_axis.unsqueeze(3)).squeeze()
            DIP_Y_axis = torch.matmul(temp_R, PIP_Y_axis.unsqueeze(3)).squeeze()
            DIP_bones_xz = DIP_bones - _inner_product(DIP_bones, DIP_Y_axis).unsqueeze(2) * DIP_Y_axis
            DIP_theta_flexion = _angle_between(DIP_bones_xz, DIP_Z_axis)
            DIP_theta_abduction = _angle_between(DIP_bones_xz, DIP_bones)
            tmp = _inner_product(DIP_bones, DIP_X_axis)
            DIP_theta_flexion = torch.where(tmp < 0, -DIP_theta_flexion, DIP_theta_flexion)
            tmp = _inner_product(DIP_bones, DIP_Y_axis)
            DIP_theta_abduction = torch.where(tmp < 0, -DIP_theta_abduction, DIP_theta_abduction)

            temp_axis = _normalize(_cross_product(DIP_Z_axis, DIP_bones))
            temp_alpha = _angle_between(DIP_Z_axis, DIP_bones)
            temp_R = _axangle2mat(axis=temp_axis, angle=temp_alpha)

            TIP_X_axis = torch.matmul(temp_R, DIP_X_axis.unsqueeze(3)).squeeze()
            TIP_Y_axis = torch.matmul(temp_R, DIP_Y_axis.unsqueeze(3)).squeeze()
            TIP_bones_xz = TIP_bones - _inner_product(TIP_bones, TIP_Y_axis).unsqueeze(2) * TIP_Y_axis
            TIP_theta_flexion = _angle_between(TIP_bones_xz, TIP_Z_axis)
            TIP_theta_abduction = _angle_between(TIP_bones_xz, TIP_bones)
            tmp = _inner_product(TIP_bones, TIP_X_axis)
            TIP_theta_flexion = torch.where(tmp < 1e-6, -TIP_theta_flexion, TIP_theta_flexion)
            tmp = _inner_product(TIP_bones, TIP_Y_axis)
            TIP_theta_abduction = torch.where(tmp < 1e-6, -TIP_theta_abduction, TIP_theta_abduction)

            ALL_theta_flexion = torch.cat((PIP_theta_flexion, DIP_theta_flexion, TIP_theta_flexion), dim=-1)
            ALL_theta_abduction = torch.cat((PIP_theta_abduction, DIP_theta_abduction, TIP_theta_abduction), dim=-1)
            ALL_theta = torch.stack((ALL_theta_flexion, ALL_theta_abduction), dim=-1)

            a_loss = _calculate_joint_angle_loss(ALL_theta, self.joint_angle_limit)
            loss_dict["bmc_a"] = a_loss

        total = (self.lambda_bl * loss_dict["bmc_bl"] +
                 self.lambda_rb * loss_dict["bmc_rb"] +
                 self.lambda_a  * loss_dict["bmc_a"])
        return total, loss_dict
