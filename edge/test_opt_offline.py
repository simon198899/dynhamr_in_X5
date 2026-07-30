#!/usr/bin/env python3
"""Offline test: verify E3 optimizer + MANO forward works before camera integration."""
import sys, os, time
sys.path.insert(0, "/app/dynhamr")
sys.path.insert(0, "/app/dynhamr/module_e3_tracking")

import numpy as np, cv2, torch
import mediapipe as mp

# 1. Load a frame from camera to test on
W, H = 320, 320
from hobot_vio import libsrcampy as srcampy
cam = srcampy.Camera()
cam.open_cam(0, -1, -1, [W, W], [H, H], 1280, 1088)
for _ in range(8):
    nv12 = cam.get_img(2, W, H)
arr = np.frombuffer(nv12, dtype=np.uint8).reshape((H+H//2, W))
bgr = cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_NV12)
cam.close_cam()

print("1. Camera frame captured: {}".format(bgr.shape))

# 2. Run MediaPipe to get 2D keypoints + world landmarks
ext = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2,
    min_detection_confidence=0.5, min_tracking_confidence=0.5, model_complexity=0)
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
result = ext.process(rgb)
ext.close()

if result.multi_hand_landmarks is None:
    print("No hand detected in test frame — hold hand in front of camera and re-run")
    sys.exit(1)

print("2. MP detected {} hands".format(len(result.multi_hand_landmarks)))

# 3. Extract data from first detected hand
h = 0
kps_2d = np.array([[lm.x*W, lm.y*H] for lm in result.multi_hand_landmarks[h].landmark], dtype=np.float32)
kps_conf = np.array([lm.visibility for lm in result.multi_hand_landmarks[h].landmark], dtype=np.float32)
handedness = result.multi_handedness[h].classification[0].label if result.multi_handedness else 'Right'
is_right = 1 if handedness == 'Right' else 0

# Extract world landmarks (3D normalized)
wl = np.array([[lm.x, lm.y, lm.z] for lm in result.multi_hand_world_landmarks[h].landmark], dtype=np.float32) \
    if result.multi_hand_world_landmarks else None

print("3. Extracted: kp_2d={} conf={} wl={} is_right={}".format(
    kps_2d.shape, kps_conf.shape, wl.shape if wl is not None else None, is_right))

# 4. Load MANO and online optimizer
print("4. Loading MANO...")
from dynhamr_shared import MANO
mano = MANO(model_path="/app/dynhamr/models", is_rhand=True,
            num_pca_comps=45, flat_hand_mean=False, batch_size=1, pose2rot=True)

from module_e3_tracking.online_optimizer import OnlineHandOptimizer
from module_e3_tracking.depth_estimator import (
    estimate_hand_bbox_2d, depth_from_bbox, estimate_trans,
    estimate_root_orient_from_palm,
)

fx, fy, cx, cy = 320., 320., 160., 160.

# 5. Estimate initial trans and root_orient
bbox = estimate_hand_bbox_2d(kps_2d)
depth = depth_from_bbox(bbox, fx)
trans_init = estimate_trans(kps_2d[0], depth, fx, fy, cx, cy)
root_init = np.zeros(3, dtype=np.float32)
if wl is not None:
    ro = estimate_root_orient_from_palm(wl)
    if ro is not None:
        root_init = ro

print("5. Init → trans=[{:.3f} {:.3f} {:.3f}] depth={:.3f}".format(*trans_init, depth))
print("   root_orient=[{:.3f} {:.3f} {:.3f}]".format(*root_init))

# 6. Run online optimizer
opt = OnlineHandOptimizer(mano, fx, fy, cx, cy, lr=0.01, steps=5)
opt.set_init(trans_init, root_init, np.zeros(45, dtype=np.float32))

print("6. Running optimizer (5 steps)...")

# Pre-optimization loss
from dynhamr_shared.utils import run_mano
trans_t = torch.from_numpy(trans_init.reshape(1,1,3)).float(); trans_t.requires_grad = True
root_t  = torch.from_numpy(root_init.reshape(1,1,3)).float(); root_t.requires_grad = True
pose_t  = torch.zeros(1, 1, 45)
right_t = torch.tensor([[float(is_right)]])

out_pre = run_mano(mano, trans_t, root_t, pose_t, right_t)
j3d = out_pre['joints'][0,0]  # (21,3)
z = torch.clamp(j3d[:,2:3], min=0.01)
proj_pre = torch.cat([j3d[:,:1]*fx/z+cx, j3d[:,1:2]*fy/z+cy], dim=-1)
obs_t = torch.tensor(kps_2d)
err_pre = ((proj_pre - obs_t)**2).sum(dim=-1).detach().numpy()
print("   Pre-opt  j2d error: mean={:.1f} max={:.1f} px".format(err_pre.mean(), err_pre.max()))

t0 = time.time()
result = opt.optimize(kps_2d, kps_conf, is_right)
ms = (time.time()-t0)*1000
print("   Optimizer done in {:.0f}ms".format(ms))

if result:
    print("   Optimized trans:  [{:.3f} {:.3f} {:.3f}]".format(*result['trans']))
    print("   Optimized rot:    [{:.3f} {:.3f} {:.3f}]".format(*result['root_orient']))
    print("   Losses: j2d={:.2f} smooth={:.4f} pose={:.4f} depth={:.2f}".format(
        result['losses'].get('joints2d', -1),
        result['losses'].get('smooth', -1),
        result['losses'].get('pose_prior', -1),
        result['losses'].get('depth', -1)))

# 7. Re-project optimized 3D joints to 2D and compare with MP keypoints
from dynhamr_shared.utils import run_mano
trans_t = torch.from_numpy(result['trans'].reshape(1,1,3)).float()
root_t  = torch.from_numpy(result['root_orient'].reshape(1,1,3)).float()
pose_t  = torch.from_numpy(result['hand_pose'].reshape(1,1,45)).float()
right_t = torch.tensor([[float(is_right)]])

out = run_mano(mano, trans_t, root_t, pose_t, right_t)
joints3d = out['joints'][0,0].numpy()  # (21, 3)

# Project to 2D
z3 = np.maximum(joints3d[:, 2:3], 0.01)
proj_2d = np.hstack([joints3d[:,:1]*fx/z3 + cx, joints3d[:,1:2]*fy/z3 + cy])

# Compute per-joint error
err = np.sqrt(((proj_2d - kps_2d)**2).sum(axis=1))
print("\n7. Reprojection error per joint (px):")
print("   mean={:.1f} median={:.1f} max={:.1f}".format(err.mean(), np.median(err), err.max()))

# 8. Visual overlay
disp = bgr.copy()
for i in range(21):
    cv2.circle(disp, tuple(kps_2d[i].astype(int)), 4, (50,255,100), -1)  # green: MP
    cv2.circle(disp, tuple(proj_2d[i].astype(int)), 3, (50,100,255), -1)  # orange: MANO
cv2.imwrite("/tmp/e3_opt_test.png", disp)
print("   Saved overlay: /tmp/e3_opt_test.png (green=MP, orange=MANO)")
print("\nE3 offline test PASSED")
