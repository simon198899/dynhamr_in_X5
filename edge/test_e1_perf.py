#!/usr/bin/env python3
"""E1 performance test with frame-skipping. Measures effective FPS at various skip rates."""
import sys, os, time
import numpy as np
sys.path.insert(0, "/app/dynhamr/module_e1_perception")
from camera_capture import CameraCapture
from keypoint_2d import HandKeypointExtractor, HandTrackerSimple

W, H = 640, 640

for skip in [1, 2, 3, 6]:
    cam = CameraCapture(ai_width=W, ai_height=H)
    cam.open()
    ext = HandKeypointExtractor(max_num_hands=2, min_detection_confidence=0.5)
    ext.open()
    tracker = HandTrackerSimple()

    # Warmup
    frame = cam.get_frame()
    result = ext.detect(frame.bgr)
    tracker.update(frame.bgr, result)

    # Benchmark
    mp_times = []
    tr_times = []
    t0 = time.time()
    n = 30
    for i in range(n):
        frame = cam.get_frame()
        t1 = time.time()
        if i % skip == 0:
            result = ext.detect(frame.bgr)
            tracker.update(frame.bgr, result)
            mp_times.append((time.time()-t1)*1000)
        else:
            result = tracker.track(frame.bgr)
            tr_times.append((time.time()-t1)*1000)

    elapsed = time.time() - t0
    fps = n / elapsed
    mp_avg = np.mean(mp_times) if mp_times else 0
    tr_avg = np.mean(tr_times) if tr_times else 0
    print("skip={}: {:.1f}FPS  mp={:.0f}ms(x{})  track={:.1f}ms(x{})".format(
        skip, fps, mp_avg, len(mp_times), tr_avg, len(tr_times)))

    cam.close()
    ext.close()

print("\nDone.")
