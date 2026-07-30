#!/usr/bin/env python3
"""Verify MANO model loading and forward pass on RDK X5."""
import sys, time, torch
sys.path.insert(0, "/app/dynhamr")
from dynhamr_shared import MANO, run_mano

model_path = "/app/dynhamr/models"
print("Loading MANO...")
mano = MANO(model_path=model_path, is_rhand=True,
            num_pca_comps=45, flat_hand_mean=False, batch_size=30, pose2rot=True)

trans = torch.randn(1, 30, 3) * 0.05
root_o = torch.randn(1, 30, 3) * 0.3
body_p = torch.randn(1, 30, 45) * 0.2
is_r = torch.ones(1, 1)

# Warmup
_ = run_mano(mano, trans, root_o, body_p, is_r)

# Benchmark
t0 = time.time()
for _ in range(20):
    out = run_mano(mano, trans, root_o, body_p, is_r)
ms = (time.time() - t0) / 20 * 1000

j_shape = out["joints"].shape
v_shape = out["vertices"].shape
print(f"30-frame batch: {ms:.1f}ms avg, {ms/30:.1f}ms per-frame")
print(f"joints shape: {j_shape}")
print(f"verts  shape: {v_shape}")

# Also test single-frame
mano1 = MANO(model_path=model_path, is_rhand=True,
             num_pca_comps=45, flat_hand_mean=False, batch_size=1, pose2rot=True)
trans1 = torch.zeros(1, 1, 3)
root1 = torch.zeros(1, 1, 3)
pose1 = torch.zeros(1, 1, 45)
right1 = torch.ones(1, 1)

t0 = time.time()
for _ in range(100):
    out1 = run_mano(mano1, trans1, root1, pose1, right1)
ms1 = (time.time() - t0) / 100 * 1000
wrist = out1["joints"][0, 0, 0, :].tolist()
print(f"\nsingle-frame: {ms1:.1f}ms avg")
print(f"wrist (rest pose): {wrist}")

# Show model directory
import os
print(f"\n/app/dynhamr/models/ contents:")
for f in sorted(os.listdir(model_path)):
    size = os.path.getsize(os.path.join(model_path, f))
    print(f"  {f}  ({size/1024:.0f} KB)")

print("\nMANO model verified!")
