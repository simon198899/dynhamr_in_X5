#!/usr/bin/env python3
"""Capture 5 seconds, save frames with hand keypoints as images."""
import sys, os, time
sys.path.insert(0, "/app/dynhamr/module_e1_perception")
import numpy as np, cv2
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

# Hand skeleton connections
CONN = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),
        (10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),
        (18,19),(19,20),(5,9),(9,13),(13,17)]

os.makedirs("/app/dynhamr/e1_preview", exist_ok=True)

print("Capturing for 5 seconds — put your hand in front of the camera!")
print("Saving frames to /app/dynhamr/e1_preview/ ...")
t0 = time.time()
saved = 0
while time.time() - t0 < 5:
    frame = cam.get_frame()
    result = ext.detect(frame.bgr)

    disp = frame.bgr.copy()
    for h in range(result.keypoints.shape[0]):
        kp = result.keypoints[h]
        color = (50, 200, 100)  # green
        for i, j in CONN:
            if kp[i,0] > 0 and kp[j,0] > 0:
                cv2.line(disp, tuple(kp[i].astype(int)), tuple(kp[j].astype(int)), color, 2)
        for i in range(21):
            cv2.circle(disp, tuple(kp[i].astype(int)), 3, color, -1)

    elapsed = time.time() - t0
    fps = saved / elapsed if saved > 0 else 0
    cv2.putText(disp, "frame:{} {:.0f}FPS hands:{}".format(saved, fps, result.keypoints.shape[0]),
                (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    out_path = "/app/dynhamr/e1_preview/frame_{:04d}.jpg".format(saved)
    cv2.imwrite(out_path, disp)
    saved += 1

cam.close()
ext.close()
elapsed = time.time() - t0
print("Done! {} frames saved in {:.1f}s ({:.1f} FPS)".format(saved, elapsed, saved/elapsed))
print("Frames with hands: {}".format(
    sum(1 for f in os.listdir("/app/dynhamr/e1_preview/") if f.endswith(".jpg"))))
