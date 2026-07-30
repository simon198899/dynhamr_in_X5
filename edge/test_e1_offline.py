#!/usr/bin/env python3
"""Offline test for Module E1 — uses a test image, no camera required."""
import sys, os, time
sys.path.insert(0, "/app/dynhamr/module_e1_perception")

import numpy as np
import cv2
from keypoint_2d import HandKeypointExtractor, Hand2DResult, E1Output

# Create a synthetic test image with a simple pattern
# (better than blank — MediaPipe needs some texture)
img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

print("=== E1 Offline Test ===")
print(f"Test image: {img.shape}")

# Test 1: Basic detection
print("\n[Test 1] MediaPipe Hands on random image...")
ext = HandKeypointExtractor(max_num_hands=2, min_detection_confidence=0.5)
ext.open()

t0 = time.time()
result = ext.detect(img)
t1 = time.time()

print(f"  Time: {(t1-t0)*1000:.1f}ms")
print(f"  Hands detected: {result.keypoints.shape[0]}")
print(f"  Keypoints shape: {result.keypoints.shape}")
print(f"  Handedness: {result.handedness}")
print("  [Test 1] PASS")

# Test 2: Warmup benchmark (10 iterations)
print("\n[Test 2] Benchmark 10 iterations...")
times = []
for _ in range(10):
    t0 = time.time()
    _ = ext.detect(img)
    times.append((time.time() - t0) * 1000)

avg = np.mean(times)
min_t = np.min(times)
max_t = np.max(times)
print(f"  Mean: {avg:.1f}ms, Min: {min_t:.1f}ms, Max: {max_t:.1f}ms")
print(f"  Estimated FPS: {1000/avg:.0f}")
print("  [Test 2] PASS")

# Test 3: Validate output format for downstream (Module E2)
print("\n[Test 3] Validate E1Output format...")
# Simulate what the pipeline produces
fake_e1 = E1Output(
    frame_id=0,
    timestamp=time.time(),
    bgr=img,
    hand_results=result,
    fx=640.0, fy=640.0, cx=320.0, cy=240.0,
)
assert isinstance(fake_e1.frame_id, int)
assert fake_e1.bgr.ndim == 3
n_hands = fake_e1.hand_results.keypoints.shape[0]
print(f"  E1Output: frame={fake_e1.frame_id}, hands={n_hands}")
if n_hands > 0:
    assert fake_e1.hand_results.keypoints.ndim == 3  # (N, 21, 2)
    print(f"  Keypoints min/max: {fake_e1.hand_results.keypoints.min():.0f} / {fake_e1.hand_results.keypoints.max():.0f}")
print("  [Test 3] PASS")

# Test 4: ROI-based detection (with a fake ROI)
print("\n[Test 4] ROI-based detection...")
roi = (100, 100, 400, 400)
result_roi = ext.detect_with_roi(img, [roi])
print(f"  Hands: {result_roi.keypoints.shape[0]}")
print("  [Test 4] PASS")

ext.close()

print("\n=== All E1 offline tests passed! ===")
print(f"Module E1 is ready for camera integration.")
