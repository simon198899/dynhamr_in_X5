#!/usr/bin/env python3
"""Quick E1 preview — capture 3s, save sampled frames as PNG."""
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

frame = cam.get_frame()
_ = ext.detect(frame.bgr)

CONN = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),
        (10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),
        (18,19),(19,20),(5,9),(9,13),(13,17)]

os.makedirs("/app/dynhamr/e1_preview", exist_ok=True)

# Capture with detect_every=1 for best keypoint quality
saved = 0
t0 = time.time()
print("Capturing — put hand in front of camera...")
while time.time() - t0 < 4:
    frame = cam.get_frame()
    result = ext.detect(frame.bgr)

    disp = frame.bgr.copy()
    for h in range(result.keypoints.shape[0]):
        kp = result.keypoints[h]
        for i, j in CONN:
            if kp[i,0] > 0 and kp[j,0] > 0:
                cv2.line(disp, tuple(kp[i].astype(int)),
                         tuple(kp[j].astype(int)), (50,255,100), 2)
        for i in range(21):
            cv2.circle(disp, tuple(kp[i].astype(int)), 3, (50,255,100), -1)
        if result.handedness and h < len(result.handedness):
            cv2.putText(disp, result.handedness[h],
                        tuple(kp[0].astype(int)+[5,-10]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,200,50), 2)

    fps = saved / max(time.time()-t0, 0.01)
    cv2.putText(disp, "frame:{} {:.0f}FPS hands:{}".format(saved, fps, result.keypoints.shape[0]),
                (8,24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)

    # Save every 8th frame = ~6 samples total
    if saved % 8 == 0:
        path = "/app/dynhamr/e1_preview/sample_{:02d}.png".format(saved)
        cv2.imwrite(path, disp)
    saved += 1

cam.close(); ext.close()
print("Done. {} frames, {:.1f}s ".format(saved, time.time()-t0))
print("Files:")
for f in sorted(os.listdir("/app/dynhamr/e1_preview/")):
    if f.endswith('.png'):
        print("  {}".format(f))
