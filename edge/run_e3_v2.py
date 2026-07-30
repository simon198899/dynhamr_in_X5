#!/usr/bin/env python3
"""E1+E3 integrated v2 — built on working v3 pipeline + E3 3D tracking."""
import sys, os, time, threading
import numpy as np, cv2

sys.path.insert(0, "/app/dynhamr/module_e1_perception")
sys.path.insert(0, "/app/dynhamr/module_e3_tracking")
sys.path.insert(0, "/app/dynhamr")

from camera_capture import CameraCapture
from keypoint_2d import HandKeypointExtractor, HandTrackerSimple
from e3_pipeline import E3Pipeline

W, H = 320, 320
FX, FY, CX, CY = 320.0, 320.0, 160.0, 160.0

CONN = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),
        (10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),
        (18,19),(19,20),(5,9),(9,13),(13,17)]


def project_3d(pts, fx, fy, cx, cy):
    p = pts.reshape(-1, 3); z = np.maximum(p[:,2:3], 0.01)
    return np.hstack([p[:,:1]*fx/z+cx, p[:,1:2]*fy/z+cy])


def draw_skel(disp, kps, color, t=2):
    for i,j in CONN:
        a,b = kps[i], kps[j]
        if 0<a[0]<W and 0<a[1]<H and 0<b[0]<W and 0<b[1]<H:
            cv2.line(disp, tuple(a.astype(int)), tuple(b.astype(int)), color, t)


def main():
    # Camera
    cam = CameraCapture(ai_width=W, ai_height=H); cam.open()
    # MediaPipe
    ext = HandKeypointExtractor(max_num_hands=2, min_detection_confidence=0.5); ext.open()
    tracker = HandTrackerSimple()
    # E3
    e3 = E3Pipeline(model_dir="/app/dynhamr/models", fx=FX, fy=FY, cx=CX, cy=CY,
                    real_hand_w=0.10, kalman_dt=1.0/60); e3.open()

    # Thread-safe state
    lk = threading.Lock()
    shared = type('S', (), {'nv12': None, 'mp_done': 0, 'running': True,
                            'mp_2d': None, 'mp_confidence': None,
                            'mp_world': None, 'mp_handedness': None,
                            'mp_bbox': None, 'mp_frame_id': 0})()

    def mp_bg():
        while shared.running:
            # MP captures its OWN frame (avoids shared buffer timing issues)
            nv = cam._cam.get_img(2, W, H)
            if nv is None: time.sleep(0.10); continue
            arr = np.frombuffer(nv, dtype=np.uint8).reshape((H+H//2, W))
            bgr = cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_NV12)
            try:
                r = ext.detect(bgr)
                with lk: tracker.update(bgr, r)
                shared.mp_done += 1
            except: pass
            time.sleep(0.20)

    # Warmup
    nv12 = cam._cam.get_img(2, W, H)
    arr = np.frombuffer(nv12, dtype=np.uint8).reshape((H+H//2, W))
    r = ext.detect(cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_NV12))
    tracker.update(cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_NV12), r)
    threading.Thread(target=mp_bg, daemon=True).start()

    cv2.namedWindow("E3-Hands", cv2.WINDOW_NORMAL); cv2.resizeWindow("E3-Hands", 960, 960)
    fc = 0; t0 = time.time(); ft = []

    while True:
        nv12 = cam._cam.get_img(2, W, H)
        if nv12 is None: continue
        with lk: shared.nv12 = nv12; fc += 1
        t_f = time.time()

        y = np.frombuffer(nv12, dtype=np.uint8, count=W*H).reshape((H,W))
        gray = cv2.cvtColor(y, cv2.COLOR_GRAY2BGR)

        with lk: e1r = tracker.track(gray)

        class P: pass
        p = P(); p.frame_id=fc; p.timestamp=time.time(); p.bgr=gray; p.hand_results=e1r
        e3r = e3.process(p)
        ft.append((time.time()-t_f)*1000)

        # Display
        disp = gray.copy()
        for h in range(e1r.keypoints.shape[0]):
            draw_skel(disp, e1r.keypoints[h], (50,255,100), 2)
        for hd in e3r['hands']:
            kp3 = project_3d(hd['joints3d'], FX, FY, CX, CY)
            draw_skel(disp, kp3, (255,100,50), 1)

        fps = fc/max(time.time()-t0,0.001); n = e1r.keypoints.shape[0]
        cv2.rectangle(disp,(0,0),(W,62),(20,20,20),-1)
        cv2.putText(disp,"E3 {}FPS MP:{} hands:{}".format(int(fps), shared.mp_done, n),
            (6,14), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0,255,0), 1)
        if e3r['hands']:
            h0 = e3r['hands'][0]
            t3 = h0['trans']
            cv2.putText(disp,"wrist:[{:.2f} {:.2f} {:.2f}]m d:{:.2f}m".format(
                t3[0],t3[1],t3[2],h0['depth']),
                (6,30), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200,200,200), 1)
            ls = h0.get('opt_losses', {})
            if ls:
                cv2.putText(disp,"opt:j2d={:.1f} sm={:.2f} pose={:.2f}".format(
                    ls.get('joints2d',0), ls.get('smooth',0), ls.get('pose_prior',0)),
                    (6,50), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255,200,100), 1)

        cv2.imshow("E3-Hands", disp)
        if cv2.waitKey(1)&0xFF in (ord('q'),27): break
        if fc%90==0:
            print("[E3v2] {}f {:.0f}FPS {:.0f}ms MP:{} h:{}".format(
                fc, fps, np.mean(ft[-60:]), shared.mp_done, n), flush=True)

    shared.running = False; cam.close(); ext.close(); e3.close(); cv2.destroyAllWindows()
    print("[E3v2] {}f {:.1f}s {:.0f}FPS".format(
        fc, time.time()-t0, fc/max(time.time()-t0,0.001)), flush=True)

main()
