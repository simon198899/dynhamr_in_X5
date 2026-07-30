#!/usr/bin/env python3
"""Camera test for Module E1 — real MIPI frames with MediaPipe Hands."""
import sys, os, time, signal
sys.path.insert(0, "/app/dynhamr/module_e1_perception")

import numpy as np
import cv2

from camera_capture import CameraCapture
from keypoint_2d import HandKeypointExtractor

# MediaPipe hand skeleton connections
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]

C_LEFT = (255, 100, 50)
C_RIGHT = (50, 200, 100)

running = True
def on_stop(sig, frame):
    global running; running = False

def main():
    global running
    signal.signal(signal.SIGINT, on_stop)
    signal.signal(signal.SIGTERM, on_stop)

    W, H = 640, 640

    print("Opening camera...")
    cam = CameraCapture(ai_width=W, ai_height=H)
    cam.open()

    print("Opening MediaPipe Hands...")
    ext = HandKeypointExtractor(max_num_hands=2, min_detection_confidence=0.5)
    ext.open()

    # Warmup
    frame = cam.get_frame()
    _ = ext.detect(frame.bgr)
    print("Warmup done\n")

    # Try to open display
    os.environ.setdefault("DISPLAY", ":0")
    try:
        cv2.namedWindow("E1-Camera", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("E1-Camera", 960, 960)
        has_display = True
    except:
        has_display = False
        print("No display available, logging stats only")

    fc = 0
    t_start = time.time()
    mp_times = []

    while running:
        frame = cam.get_frame()

        t0 = time.time()
        result = ext.detect(frame.bgr)
        mp_ms = (time.time() - t0) * 1000
        mp_times.append(mp_ms)
        fc += 1

        n_hands = result.keypoints.shape[0]

        if has_display:
            disp = frame.bgr.copy()
            for h in range(n_hands):
                kp = result.keypoints[h]
                color = C_LEFT if (result.handedness and h < len(result.handedness)
                                   and result.handedness[h] == 'Left') else C_RIGHT
                for i, j in CONNECTIONS:
                    if kp[i, 0] > 0 and kp[j, 0] > 0:
                        cv2.line(disp, tuple(kp[i].astype(int)),
                                 tuple(kp[j].astype(int)), color, 2, cv2.LINE_AA)
                for i in range(21):
                    cv2.circle(disp, tuple(kp[i].astype(int)), 3, color, -1)
                label = result.handedness[h] if h < len(result.handedness) else '?'
                cv2.putText(disp, label, tuple(kp[0].astype(int) + [5, -10]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            elapsed = time.time() - t_start
            fps = fc / elapsed if elapsed > 0 else 0
            avg_mp = np.mean(mp_times[-30:]) if mp_times else 0
            cv2.rectangle(disp, (0, 0), (W, 28), (20, 20, 20), -1)
            cv2.putText(disp,
                f"E1 | {fc}f | {fps:.0f}FPS | MP:{avg_mp:.0f}ms | Hands:{n_hands}",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

            cv2.imshow("E1-Camera", disp)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        if fc % 30 == 0:
            elapsed = time.time() - t_start
            fps = fc / elapsed
            avg_mp = np.mean(mp_times[-30:])
            print(f"  [{fc}f] {fps:.0f}FPS  MP:{avg_mp:.0f}ms  hands:{n_hands}  "
                  f"hd:{result.handedness}")

    cam.close()
    ext.close()
    if has_display:
        cv2.destroyAllWindows()

    elapsed = time.time() - t_start
    avg_mp = np.mean(mp_times)
    print(f"\nDone. {fc} frames in {elapsed:.1f}s, {fc/elapsed:.1f} FPS avg")
    print(f"MediaPipe: mean={avg_mp:.0f}ms, min={np.min(mp_times):.0f}ms, max={np.max(mp_times):.0f}ms")

if __name__ == "__main__":
    main()
