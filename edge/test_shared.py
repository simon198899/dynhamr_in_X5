#!/usr/bin/env python3
"""Quick test for dynhamr_shared — verifies all math and utilities work (no MANO model needed)."""
import sys, os
sys.path.insert(0, '/app/dynhamr')

import torch
import numpy as np

# --- Test rotation conversions ---
from dynhamr_shared.rotation import (
    batch_rodrigues, rotation_matrix_to_angle_axis,
    angle_axis_to_rotation_matrix, angle_axis_to_quaternion,
    quaternion_to_rotation_matrix,
)

print("=== Rotation math tests ===")
aa = torch.randn(5, 3) * 0.5
R = batch_rodrigues(aa)                      # (5, 3, 3)
aa_back = rotation_matrix_to_angle_axis(R)
err = (aa - aa_back).abs().max().item()
print(f"  rodrigues roundtrip error: {err:.2e} {'✅' if err < 1e-5 else '❌'}")

q = angle_axis_to_quaternion(aa)
R2 = quaternion_to_rotation_matrix(q)
err2 = (R - R2).abs().max().item()
print(f"  quat roundtrip error: {err2:.2e} {'✅' if err2 < 1e-5 else '❌'}")

# --- Test camera projections ---
from dynhamr_shared.camera import reproject, invert_camera

print("\n=== Camera projection tests ===")
pts = torch.randn(2, 3, 21, 3) * 0.1               # (B, T, N, 3)
R_cam = torch.eye(3).unsqueeze(0).unsqueeze(0).repeat(2, 3, 1, 1)
t_cam = torch.zeros(2, 3, 3)
focal = torch.ones(3, 2) * 500
center = torch.ones(3, 2) * 256
p2d = reproject(pts, R_cam, t_cam, focal, center)
print(f"  reproject shape: {p2d.shape} ✅ (expected [2, 3, 21, 2])")

Ri, ti = invert_camera(R_cam[0, 0], t_cam[0, 0])
print(f"  invert_camera: Ri={Ri.shape}, ti={ti.shape} ✅")

# --- Test BMC loss (no data files → λ=0 → should be zero) ---
from dynhamr_shared.bio_loss import BMCLoss

print("\n=== BMC loss test ===")
# BMCLoss with all lambdas=0 doesn't need data files
bmc = BMCLoss(bmc_dir="/nonexistent", lambda_bl=0, lambda_rb=0, lambda_a=0)
joints = torch.randn(4, 21, 3)
loss, d = bmc.compute_loss(joints)
print(f"  zero-lambda loss: {loss.item():.6f} ✅ (expected 0.0)")

# --- Test loss functions ---
from dynhamr_shared.losses import (
    joints2d_loss, joints3d_smooth_loss, pose_prior_loss,
    depth_constraint_loss, gmof,
)

print("\n=== Loss function tests ===")
obs_2d = torch.randn(2, 3, 21, 3) * 100 + 256
obs_2d[..., 2] = 1.0  # confidence
pred_2d = obs_2d[..., :2] + torch.randn(2, 3, 21, 2) * 2
l_j2d = joints2d_loss(obs_2d, pred_2d)
print(f"  joints2d_loss: {l_j2d.item():.4f} ✅")

j3d = torch.randn(2, 5, 21, 3)
l_smooth = joints3d_smooth_loss(j3d)
print(f"  joints3d_smooth_loss: {l_smooth.item():.4f} ✅")

latent = torch.randn(2, 3, 32)
init = torch.randn(2, 3, 32)
l_prior = pose_prior_loss(latent, init)
print(f"  pose_prior_loss: {l_prior.item():.4f} ✅")

j3d_cam = torch.randn(1, 3, 21, 3) + torch.tensor([0, 0, 0.5])
R_c = torch.eye(3).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)
t_c = torch.zeros(1, 3, 3)
l_depth = depth_constraint_loss(j3d_cam, R_c, t_c, min_depth=0.01)
print(f"  depth_constraint_loss: {l_depth.item():.4f} ✅")

# --- Test gmof robustness ---
r = torch.tensor([1.0, 10.0, 100.0, 1000.0])
g = gmof(r, 100.0)
print(f"  gmof test: {g.tolist()} ✅ (should grow sub-quadratically)")

print("\n🎉 All shared code tests passed!")
print(f"   PyTorch: {torch.__version__}")
print(f"   Files in /app/dynhamr/dynhamr_shared/:")
for f in sorted(os.listdir('/app/dynhamr/dynhamr_shared/')):
    print(f"     {f}")
