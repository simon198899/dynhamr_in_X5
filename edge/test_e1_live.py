#!/usr/bin/env python3
"""Live test: Camera + MediaPipe Hands on RDK X5."""
import sys, os, time
import numpy as np, cv2

sys.path.insert(0, "/app/dynhamr/module_e1_perception")
from camera_capture import CameraCapture
from keypoint_2d import HandKeypointExtractor

W, H = 640, 640
cam = CameraCapture(ai_width=W, ai_height=H)
cam.open()

ext = HandKeypointExtractor(max_num_hands=2, min_detection_confidence=0.5)
ext.open()

# Warmup
frame = cam.get_frame()
_ = ext.detect(frame.bgr)
_ = ext.detect(frame.bgr)

fc = 0
t0 = time.time()
mp_times = []
no_hand_count = 0

print("Running 60 frames...")
while fc < 60:
    frame = cam.get_frame()
    t1 = time.time()
    result = ext.detect(frame.bgr)
    mp_ms = (time.time() - t1) * 1000
    mp_times.append(mp_ms)
    fc += 1

    if result.keypoints.shape[0] == 0:
        no_hand_count += 1

    if fc % 10 == 0:
        e = time.time() - t0
        avg = np.mean(mp_times[-10:])
        h = result.keypoints.shape[0]
        print("  [{}/60] {:.1f}FPS  mp={:.0f}ms  hands={}".format(
            fc, fc/e, avg, h))

cam.close()
ext.close()

elapsed = time.time() - t0
print("\n=== E1 Live Test Results ===")
print("Frames: {} in {:.1f}s".format(fc, elapsed))
print("FPS: {:.1f}".format(fc/elapsed))
print("MediaPipe: mean={:.0f}ms  min={:.0f}ms  max={:.0f}ms".format(
    np.mean(mp_times), np.min(mp_times), np.max(mp_times)))
print("Frames w/o hands: {}/{}".format(no_hand_count, fc))
