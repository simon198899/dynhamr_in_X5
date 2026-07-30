#!/usr/bin/env python3
"""Pure synthetic test: verify optimizer converges trans+root_orient using MANO forward."""
import sys, os, time
sys.path.insert(0, "/app/dynhamr")
sys.path.insert(0, "/app/dynhamr/module_e3_tracking")
import numpy as np, torch

from dynhamr_shared import MANO, run_mano
from online_optimizer import OnlineHandOptimizer

fx, fy, cx, cy = 320., 320., 160., 160.

# 1. Load MANO
mano = MANO(model_path="/app/dynhamr/models", is_rhand=True,
            num_pca_comps=45, flat_hand_mean=False, batch_size=1, pose2rot=True)

# 2. Ground truth trans + root_orient
gt_trans = np.array([-0.05, 0.02, 0.40], dtype=np.float32)
gt_root = np.array([0.3, -0.1, -0.8], dtype=np.float32)
hand_pose = np.zeros(45, dtype=np.float32)

# 3. Generate "ground truth" 2D keypoints by running MANO + projecting
tt = torch.from_numpy(gt_trans.reshape(1,1,3)).float()
rt = torch.from_numpy(gt_root.reshape(1,1,3)).float()
pt = torch.zeros(1, 1, 45)
out = run_mano(mano, tt, rt, pt, torch.tensor([[1.]]))
j3d = out['joints'][0,0]  # (21,3)

z = np.maximum(j3d[:,2:3], 0.01)
gt_2d = np.hstack([j3d[:,:1]*fx/z+cx, j3d[:,1:2]*fy/z+cy])
gt_conf = np.ones(21, dtype=np.float32) * 0.9

print("1. GT trans=[{:.3f} {:.3f} {:.3f}] rot=[{:.2f} {:.2f} {:.2f}]".format(*gt_trans, *gt_root))

# 4. Initialize optimizer with WRONG values
init_trans = gt_trans + np.array([0.1, 0.1, 0.3], dtype=np.float32)  # 10cm+30cm off
init_root = np.array([0.0, 0.0, 0.0], dtype=np.float32)  # identity rotation
print("2. Init trans=[{:.3f} {:.3f} {:.3f}] rot=[{:.2f} {:.2f} {:.2f}]".format(*init_trans, *init_root))

# Pre-opt error
tt2 = torch.from_numpy(init_trans.reshape(1,1,3))
rt2 = torch.from_numpy(init_root.reshape(1,1,3))
out2 = run_mano(mano, tt2, rt2, pt, torch.tensor([[1.]]))
j3d2 = out2['joints'][0,0].numpy()  # numpy
z2 = np.maximum(j3d2[:,2:3], 0.01)
proj2 = np.hstack([j3d2[:,:1]*fx/z2+cx, j3d2[:,1:2]*fy/z2+cy])
err_pre = np.sqrt(((proj2 - gt_2d)**2).sum(axis=1)).mean()
print("3. Pre-opt  reproj error: {:.1f} px".format(err_pre))

# 5. Run optimizer
opt = OnlineHandOptimizer(mano, fx, fy, cx, cy, lr=0.02, steps=10)
opt.set_init(init_trans, init_root, hand_pose)

print("4. Optimizing...")
t0 = time.time()
result = opt.optimize(gt_2d, gt_conf)
ms = (time.time()-t0)*1000
print("   Done in {:.0f}ms".format(ms))

# Post-opt error
tt3 = torch.from_numpy(result['trans'].reshape(1,1,3))
rt3 = torch.from_numpy(result['root_orient'].reshape(1,1,3))
out3 = run_mano(mano, tt3, rt3, pt, torch.tensor([[1.]]))
j3d3 = out3['joints'][0,0].numpy()
z3 = np.maximum(j3d3[:,2:3], 0.01)
proj3 = np.hstack([j3d3[:,:1]*fx/z3+cx, j3d3[:,1:2]*fy/z3+cy])
err_post = np.sqrt(((proj3 - gt_2d)**2).sum(axis=1)).mean()

print("5. Post-opt reproj error: {:.1f} px ({:.0f}% reduction)".format(
    err_post, 100*(1-err_post/max(err_pre,0.01))))
print("   trans: [{:.3f} {:.3f} {:.3f}] (gt: [{:.3f} {:.3f} {:.3f}])".format(
    *result['trans'], *gt_trans))
print("   rot:   [{:.3f} {:.3f} {:.3f}] (gt: [{:.3f} {:.3f} {:.3f}])".format(
    *result['root_orient'], *gt_root))
print("   Losses: j2d={:.3f} sm={:.3f} depth={:.3f}".format(
    result['losses'].get('joints2d', -1),
    result['losses'].get('smooth', -1),
    result['losses'].get('depth', -1)))

# Check
trans_ok = np.linalg.norm(result['trans'] - gt_trans) < 0.02
rot_ok = np.linalg.norm(result['root_orient'] - gt_root) < 0.1
err_ok = err_post < 10
if trans_ok and rot_ok and err_ok:
    print("PASS: optimizer converges correctly!")
elif err_post < err_pre * 0.5:
    print("PARTIAL: error reduced >50% but didn't fully converge")
else:
    print("FAIL: optimizer did not converge")
