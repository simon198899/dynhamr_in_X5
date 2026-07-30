"""Camera projection utilities (CPU-only, torch)."""
import torch
import numpy as np


def perspective_projection(points, focal_length, camera_center,
                           rotation=None, translation=None):
    """Perspective projection of 3D points to 2D.
    :param points (B, N, 3): 3D points
    :param focal_length (B, 2): fx, fy
    :param camera_center (B, 2): cx, cy
    :param rotation (B, 3, 3): optional camera rotation
    :param translation (B, 3): optional camera translation
    :returns projected_points (B, N, 2)
    """
    batch_size = points.shape[0]
    K = torch.zeros([batch_size, 3, 3], device=points.device)
    K[:, 0, 0] = focal_length[:, 0]
    K[:, 1, 1] = focal_length[:, 1]
    K[:, 2, 2] = 1.0
    K[:, :-1, -1] = camera_center

    if rotation is not None and translation is not None:
        points = torch.einsum("bij,bkj->bki", rotation, points)
        points = points + translation.unsqueeze(1)

    projected_points = points / points[..., 2:3]
    projected_points = torch.einsum("bij,bkj->bki", K, projected_points)
    return projected_points[:, :, :-1]


def reproject(points3d, cam_R, cam_t, cam_f, cam_center):
    """Reproject 3D points into camera pixels.
    :param points3d (B, T, N, 3)
    :param cam_R (B, T, 3, 3) world-to-camera rotation
    :param cam_t (B, T, 3) world-to-camera translation
    :param cam_f (T, 2) or (B, T, 2) focal lengths
    :param cam_center (T, 2) or (B, T, 2) principal point
    :returns points2d (B, T, N, 2)
    """
    B, T, N, _ = points3d.shape
    points3d = torch.einsum("btij,btnj->btni", cam_R, points3d)
    points3d = points3d + cam_t[..., None, :]
    points2d = points3d[..., :2] / points3d[..., 2:3]
    points2d = cam_f[None, :, None] * points2d + cam_center[None, :, None]
    return points2d


def invert_camera(R, t):
    """Invert camera extrinsics.
    :param R (*, 3, 3): world-to-camera rotation
    :param t (*, 3): world-to-camera translation
    :returns Ri (*, 3, 3), ti (*, 3)
    """
    R = R.clone().detach() if isinstance(R, torch.Tensor) else torch.tensor(R)
    t = t.clone().detach() if isinstance(t, torch.Tensor) else torch.tensor(t)
    Ri = R.transpose(-1, -2)
    ti = -torch.einsum("...ij,...j->...i", Ri, t)
    return Ri, ti


def compose_cameras(R1, t1, R2, t2):
    """Compose [R1,t1] ∘ [R2,t2].
    :returns R (*, 3, 3), t (*, 3)
    """
    R = torch.einsum("...ij,...jk->...ik", R1, R2)
    t = t1 + torch.einsum("...ij,...j->...i", R1, t2)
    return R, t
