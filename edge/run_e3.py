#!/usr/bin/env python3
"""E1+E3 integrated pipeline — 2D + 3D hand tracking on HDMI.

Green: E1 2D (optical-flow smooth)  |  Blue: E3 MANO 3D→2D reprojection
"""
import sys, os, time, threading
import numpy as np, cv2

sys.path.insert(0, "/app/dynhamr/module_e1_perception")
sys.path.insert(0, "/app/dynhamr/module_e3_tracking")
sys.path.insert(0, "/app/dynhamr")

from camera_capture import CameraCapture
from keypoint_2d import HandKeypointExtractor, HandTrackerSimple
from e3_pipeline import E3Pipeline

W, H = 320, 320
FX, FY = 320.0, 320.0
CX, CY = 160.0, 160.0

CONN = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),
        (10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),
        (18,19),(19,20),(5,9),(9,13),(13,17)]


class SharedState:
    """Mutable container for cross-thread data."""
    def __init__(self):
        self.nv12 = None
        self.mp_done = 0
        self.mp_running = True


def project_3d(points_3d, fx, fy, cx, cy):
    """Perspective projection: 3D (meters) → 2D (pixels)."""
    p = points_3d.reshape(-1, 3)
    z = np.maximum(p[:, 2:3], 0.01)
    u = p[:, 0:1] * fx / z + cx
    v = p[:, 1:2] * fy / z + cy
    return np.hstack([u, v])


def draw_skel(disp, kps, color, thick=2):
    """Draw 21-point hand skeleton."""
    kp = kps.reshape(-1, 2)
    for i, j in CONN:
        a, b = kp[i], kp[j]
        if 0 < a[0] < W and 0 < a[1] < H and 0 < b[0] < W and 0 < b[1] < H:
            cv2.line(disp, tuple(a.astype(int)), tuple(b.astype(int)), color, thick, cv2.LINE_AA)
    for i in range(21):
        if 0 < kp[i,0] < W and 0 < kp[i,1] < H:
            cv2.circle(disp, tuple(kp[i].astype(int)), 3, color, -1, cv2.LINE_AA)


def mp_worker(ext, tracker, shared, lk):
    """Background thread: NV12→BGR→MediaPipe→update tracker."""
    while shared.mp_running:
        with lk:
            nv12 = shared.nv12
        if nv12 is None:
            time.sleep(0.02)
            continue

        arr = np.frombuffer(nv12, dtype=np.uint8).reshape((H + H//2, W))
        bgr = cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_NV12)

        try:
            result = ext.detect(bgr)
        except:
            time.sleep(0.20)
            continue

        with lk:
            tracker.update(bgr, result)
        shared.mp_done += 1
        time.sleep(0.20)


def main():
    # Init
    cam = CameraCapture(ai_width=W, ai_height=H); cam.open()
    ext = HandKeypointExtractor(max_num_hands=2, min_detection_confidence=0.5); ext.open()
    tracker = HandTrackerSimple()
    e3 = E3Pipeline(model_dir="/app/dynhamr/models", fx=FX, fy=FY, cx=CX, cy=CY,
                    real_hand_w=0.10, kalman_dt=1.0/60); e3.open()

    shared = SharedState()
    lk = threading.Lock()

    # Warmup MP (retry until we get a frame)
    nv12 = None
    for _ in range(20):
        nv12 = cam._cam.get_img(2, W, H)
        if nv12 is not None and len(nv12) > 0:
            break
        time.sleep(0.05)
    if nv12 is None or len(nv12) == 0:
        print("ERROR: camera returned no frames", flush=True)
        return
    arr = np.frombuffer(nv12, dtype=np.uint8).reshape((H + H//2, W))
    bgr = cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_NV12)
    r = ext.detect(bgr)
    tracker.update(bgr, r)

    # Start MP background thread
    t = threading.Thread(target=mp_worker, args=(ext, tracker, shared, lk), daemon=True)
    t.start()

    # Display
    cv2.namedWindow("E3-3D-Hands", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("E3-3D-Hands", 960, 960)

    fc = 0; t0 = time.time(); last_disp = 0; frame_ms = []

    try:
        while True:
            t_frame = time.time()

            # Capture NV12 (with retry for camera sync)
            nv12 = None
            for _ in range(3):
                nv12 = cam._cam.get_img(2, W, H)
                if nv12 is not None and len(nv12) > 0:
                    break
                time.sleep(0.005)
            if nv12 is None or len(nv12) == 0:
                continue  # skip this frame, camera not ready
            with lk:
                shared.nv12 = nv12
            fc += 1

            # Fast grayscale
            y = np.frombuffer(nv12, dtype=np.uint8, count=W*H).reshape((H, W))
            gray = cv2.cvtColor(y, cv2.COLOR_GRAY2BGR)

            # E1: track 2D
            with lk:
                e1_result = tracker.track(gray)
            frame_ms.append((time.time() - t_frame) * 1000)

            # E3: 3D estimation
            class Proxy:
                def __init__(self):
                    self.frame_id = fc; self.timestamp = time.time()
                    self.bgr = gray; self.hand_results = e1_result
            e3_out = e3.process(Proxy())

            # Display
            if time.time() - last_disp < 1.0/30:
                continue
            last_disp = time.time()

            disp = gray.copy()
            n_hands = e1_result.keypoints.shape[0]

            # Green: E1 2D (live tracking)
            for h in range(n_hands):
                draw_skel(disp, e1_result.keypoints[h], (50, 255, 100), 2)

            # Blue: E3 MANO 3D reprojected
            for hand in e3_out['hands']:
                kp_proj = project_3d(hand['joints3d'], FX, FY, CX, CY)
                draw_skel(disp, kp_proj, (255, 100, 50), 1)

            # HUD
            elapsed = time.time() - t0
            fps = fc / max(elapsed, 0.001)
            cv2.rectangle(disp, (0, 0), (W, 50), (20, 20, 20), -1)
            cv2.putText(disp, "{}FPS {}ms MP:{} hands:{}".format(
                int(fps), int(np.mean(frame_ms[-60:])), shared.mp_done, n_hands),
                (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            if e3_out['hands']:
                t3 = e3_out['hands'][0]['trans']
                cv2.putText(disp, "3D wrist: [{:.2f} {:.2f} {:.2f}]m".format(*t3),
                    (6, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)

            cv2.imshow("E3-3D-Hands", disp)
            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                break

            if fc % 90 == 0:
                e = time.time() - t0
                print("[E3] {}f {:.0f}FPS {:.0f}ms MP:{} hands:{}".format(
                    fc, fc/e, np.mean(frame_ms[-60:]), shared.mp_done, n_hands), flush=True)

    finally:
        shared.mp_running = False
        cam.close(); ext.close(); e3.close(); cv2.destroyAllWindows()
        e = time.time() - t0
        print("[E3] {}f {:.1f}s {:.0f}FPS MP:{}".format(
            fc, e, fc/e, shared.mp_done), flush=True)


if __name__ == "__main__":
    main()
