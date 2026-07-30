#!/usr/bin/env python3
"""E1+E3 v3 — MP feeds full result (with world_landmarks) to E3 optimizer.

Green skeleton: E1 2D (live tracking)
Blue skeleton:  E3 MANO 3D → reprojected (runs at MP rate ~5Hz)
Orange text:    optimizer loss values (live)
"""
import sys, os, time, threading
import numpy as np, cv2

sys.path.insert(0, "/app/dynhamr/module_e1_perception")
sys.path.insert(0, "/app/dynhamr/module_e3_tracking")
sys.path.insert(0, "/app/dynhamr")

from camera_capture import CameraCapture
from keypoint_2d import HandKeypointExtractor, HandTrackerSimple
from e3_pipeline import E3Pipeline

W, H = 320, 320; FX, FY, CX, CY = 320., 320., 160., 160.
CONN = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),
        (10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),
        (18,19),(19,20),(5,9),(9,13),(13,17)]

def project3(pts, fx, fy, cx, cy):
    p = pts.reshape(-1,3); z = np.maximum(p[:,2:3],0.01)
    return np.hstack([p[:,:1]*fx/z+cx, p[:,1:2]*fy/z+cy])

def skel(disp, kps, col, t=2):
    for i,j in CONN:
        a,b=kps[i],kps[j]
        if 0<a[0]<W and 0<a[1]<H and 0<b[0]<W and 0<b[1]<H:
            cv2.line(disp, tuple(a.astype(int)), tuple(b.astype(int)), col, t)

def main():
    cam = CameraCapture(ai_width=W, ai_height=H); cam.open()
    ext = HandKeypointExtractor(max_num_hands=2, min_detection_confidence=0.5); ext.open()
    tracker = HandTrackerSimple()
    e3 = E3Pipeline(model_dir="/app/dynhamr/models", fx=FX, fy=FY, cx=CX, cy=CY,
                    real_hand_w=0.10, kalman_dt=1./60, opt_lr=0.005, opt_steps=5); e3.open()

    lk = threading.Lock()
    # Shared: tracker state (for display), plus full MP result (for E3 optimizer)
    S = type('S',(),{'nv12':None,'done':0,'run':True,
                     'mp_kp':None,'mp_conf':None,'mp_wl':None,
                     'mp_hd':None,'mp_bbox':[],'mp_fid':0,
                     'mp_fresh':False})()  # True when MP just produced new data

    def mp_bg():
        while S.run:
            nv = cam._cam.get_img(2, W, H)
            if nv is None: time.sleep(0.10); continue
            arr = np.frombuffer(nv, dtype=np.uint8).reshape((H+H//2, W))
            bgr = cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_NV12)
            try:
                r = ext.detect(bgr)
                with lk:
                    tracker.update(bgr, r)
                    if r.keypoints.shape[0] > 0:
                        S.mp_kp = r.keypoints.copy()
                        S.mp_conf = r.keypoints_conf.copy()
                        S.mp_wl = r.world_landmarks.copy() if r.world_landmarks is not None else None
                        S.mp_hd = r.handedness
                        S.mp_fresh = True  # signal main thread: new MP data
                S.done += 1
            except Exception: pass
            time.sleep(0.20)

    # Warmup
    nv12 = cam._cam.get_img(2, W, H)
    arr = np.frombuffer(nv12, dtype=np.uint8).reshape((H+H//2, W))
    bgr = cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_NV12)
    r = ext.detect(bgr); tracker.update(bgr, r)
    with lk:
        if r.keypoints.shape[0] > 0:
            S.mp_kp = r.keypoints.copy(); S.mp_conf = r.keypoints_conf.copy()
            S.mp_wl = r.world_landmarks.copy() if r.world_landmarks is not None else None
            S.mp_hd = r.handedness

    threading.Thread(target=mp_bg, daemon=True).start()

    cv2.namedWindow("E3-Hands", cv2.WINDOW_NORMAL); cv2.resizeWindow("E3-Hands", 960, 960)
    fc = 0; t0 = time.time(); ft = []; e3_cache = None

    while True:
        nv12 = cam._cam.get_img(2, W, H)
        if nv12 is None: continue
        with lk: S.nv12 = nv12; fc += 1

        y = np.frombuffer(nv12, dtype=np.uint8, count=W*H).reshape((H,W))
        gray = cv2.cvtColor(y, cv2.COLOR_GRAY2BGR)

        # --- E1: track 2D (always fresh, sub-ms) ---
        with lk: e1r = tracker.track(gray)

        # --- E3: only run optimizer when MP has fresh data (~5Hz) ---
        with lk:
            mp_kp = S.mp_kp; mp_conf = S.mp_conf; mp_wl = S.mp_wl; mp_hd = S.mp_hd
            fresh = S.mp_fresh; S.mp_fresh = False

        if fresh and mp_kp is not None and mp_wl is not None and mp_kp.shape[0] > 0:
            class ProxyHandResult:
                def __init__(self, kp, conf, wl, hd):
                    self.keypoints = kp; self.keypoints_conf = conf
                    self.world_landmarks = wl
                    self.handedness = list(hd) if hd else ['Right'] * kp.shape[0]
                    self.elapsed_ms = 0.0
            class ProxyE1:
                pass
            p = ProxyE1()
            p.frame_id = fc; p.timestamp = time.time(); p.bgr = gray
            p.hand_results = ProxyHandResult(mp_kp, mp_conf, mp_wl, mp_hd)
            e3_cache = e3.process(p)

        # --- Display ---
        disp = gray.copy()
        n_hands = 1 if e1r.keypoints.shape[0] > 0 else 0

        # Green: E1 tracking (every frame)
        for h in range(e1r.keypoints.shape[0]):
            skel(disp, e1r.keypoints[h], (50,255,100), 2)

        # Blue: E3 MANO (from cache, updated ~5Hz)
        if e3_cache and e3_cache['hands']:
            for hd in e3_cache['hands']:
                kp3 = project3(hd['joints3d'], FX, FY, CX, CY)
                skel(disp, kp3, (255,100,50), 1)

        # HUD
        fps = fc / max(time.time()-t0, 0.001)
        cv2.rectangle(disp,(0,0),(W,66),(20,20,20),-1)
        cv2.putText(disp,"E3 {}FPS MP:{} hands:{}".format(int(fps), S.done, n_hands),
            (6,13), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0,255,0), 1)

        if e3_cache and e3_cache['hands']:
            h0 = e3_cache['hands'][0]; t3 = h0['trans']
            cv2.putText(disp,"3D: [{:.2f} {:.2f} {:.2f}]m d:{:.2f}m".format(
                t3[0],t3[1],t3[2],h0['depth']),
                (6,28), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200,200,200), 1)
            ls = h0.get('opt_losses', {})
            if ls:
                cv2.putText(disp,"opt j2d={:.1f} sm={:.2f} pose={:.2f} dp={:.2f}".format(
                    ls.get('joints2d',0), ls.get('smooth',0),
                    ls.get('pose_prior',0), ls.get('depth',0)),
                    (6,48), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255,200,100), 1)
        else:
            cv2.putText(disp,"waiting for MP...",(6,28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (128,128,128), 1)

        cv2.imshow("E3-Hands", disp)
        if cv2.waitKey(1)&0xFF in (ord('q'),27): break

        if fc%90==0:
            print("[E3v3] {}f {:.0f}FPS MP:{} h:{}".format(fc, fps, S.done, n_hands), flush=True)

    S.run = False; cam.close(); ext.close(); e3.close(); cv2.destroyAllWindows()
    print("[E3v3] {}f {:.1f}s {:.0f}FPS".format(fc, time.time()-t0, fc/max(time.time()-t0,0.001)), flush=True)

main()
