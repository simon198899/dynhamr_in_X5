#!/usr/bin/env python3
"""Minimal camera test — just capture and measure FPS."""
import sys, time
import numpy as np, cv2
try:
    from hobot_vio import libsrcampy as srcampy
except:
    from hobot_vio_rdkx5 import libsrcampy as srcampy

W, H = 640, 640
cam = srcampy.Camera()
cam.open_cam(0, -1, -1, [W, W], [H, H], 1280, 1088)

for i in range(5):
    cam.get_img(2, W, H)
print("Camera open + warmup OK")

t0 = time.time()
for i in range(30):
    nv12 = cam.get_img(2, W, H)
    arr = np.frombuffer(nv12, dtype=np.uint8).reshape((H+H//2, W))
    bgr = cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_NV12)
elapsed = time.time() - t0
print("30 frames in {:.1f}s = {:.1f} FPS".format(elapsed, 30/elapsed))
print("Frame shape: {}".format(bgr.shape))
cam.close_cam()
print("Camera OK")
