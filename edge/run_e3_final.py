#!/usr/bin/env python3
"""E1+E3 final pipeline with Dyn-HaMR online optimizer."""
import sys, os, time, threading
import numpy as np, cv2

sys.path.insert(0, "/app/dynhamr/module_e1_perception")
sys.path.insert(0, "/app/dynhamr/module_e3_tracking")
sys.path.insert(0, "/app/dynhamr")

W, H = 320, 320; FX, FY, CX, CY = 320., 320., 160., 160.
CONN = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),
        (10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),
        (18,19),(19,20),(5,9),(9,13),(13,17)]

def proj3(pts, fx, fy, cx, cy):
    p = pts.reshape(-1,3); z = np.maximum(p[:,2:3],0.01)
    return np.hstack([p[:,:1]*fx/z+cx, p[:,1:2]*fy/z+cy])

def skel(disp, kps, col, t=2):
    for i,j in CONN:
        a,b=kps[i],kps[j]
        if 0<a[0]<W and 0<a[1]<H and 0<b[0]<W and 0<b[1]<H:
            cv2.line(disp, tuple(a.astype(int)), tuple(b.astype(int)), col, t)

def main():
    # ---- Init ----
    from camera_capture import CameraCapture
    cam = CameraCapture(ai_width=W, ai_height=H); cam.open()

    from keypoint_2d import HandKeypointExtractor, HandTrackerSimple
    ext = HandKeypointExtractor(max_num_hands=2, min_detection_confidence=0.5)
    ext.open()
    tracker = HandTrackerSimple()

    from e3_pipeline import E3Pipeline
    e3 = E3Pipeline(model_dir="/app/dynhamr/models", fx=FX, fy=FY, cx=CX, cy=CY,
                    real_hand_w=0.10, kalman_dt=1./60, opt_lr=0.05, opt_steps=3)
    e3.open()

    # ---- Shared state ----
    lk = threading.Lock()
    class S: pass
    S = S()
    S.done = 0; S.run = True
    S.nv12 = None     # shared NV12 buffer (main thread writes, MP reads)
    S.e3_cache = None  # updated by MP thread
    S.mp_fid = 0

    # ---- MP background thread (reads shared NV12, runs MP + optimizer) ----
    def mp_bg():
        while S.run:
            time.sleep(0.20)  # 5Hz
            with lk: nv = S.nv12
            if nv is None: continue
            arr = np.frombuffer(nv, dtype=np.uint8).reshape((H+H//2, W))
            bgr = cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_NV12)
            try:
                r = ext.detect(bgr)
                with lk: tracker.update(bgr, r)
                if r.keypoints.shape[0] > 0 and r.world_landmarks is not None:
                    class P: pass
                    p = P(); p.frame_id = S.mp_fid; p.timestamp = time.time()
                    p.bgr = bgr
                    class R: pass
                    R = R()
                    R.keypoints = r.keypoints
                    R.keypoints_conf = r.keypoints_conf
                    R.world_landmarks = r.world_landmarks
                    R.handedness = list(r.handedness) if r.handedness else ['Right']
                    R.elapsed_ms = 0.0
                    p.hand_results = R
                    with lk:
                        S.e3_cache = e3.process(p)
                        S.mp_fid += 1
                if S.mp_fid % 10 == 0:
                    has_wl = r.world_landmarks is not None
                    print("[MP] run={} h={} wl={}".format(
                        S.done, r.keypoints.shape[0], has_wl), flush=True)
                S.done += 1
            except Exception as exc:
                print("[MP] ERROR: {}".format(exc), flush=True)

    # ---- Warmup ----
    nv12 = cam._cam.get_img(2, W, H)
    arr = np.frombuffer(nv12, dtype=np.uint8).reshape((H+H//2, W))
    bgr = cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_NV12)
    r = ext.detect(bgr); tracker.update(bgr, r)
    if r.keypoints.shape[0] > 0 and r.world_landmarks is not None:
        class P: pass
        p = P(); p.frame_id=0; p.timestamp=time.time(); p.bgr=bgr
        class R: pass
        R = R(); R.keypoints=r.keypoints; R.keypoints_conf=r.keypoints_conf
        R.world_landmarks=r.world_landmarks
        R.handedness=list(r.handedness) if r.handedness else ['Right']; R.elapsed_ms=0.0
        p.hand_results=R
        S.e3_cache = e3.process(p)

    threading.Thread(target=mp_bg, daemon=True).start()

    cv2.namedWindow("E3-Hands", cv2.WINDOW_NORMAL); cv2.resizeWindow("E3-Hands", 960, 960)
    fc = 0; t0 = time.time(); disp_time = 0

    while True:
        nv12 = cam._cam.get_img(2, W, H)
        if nv12 is None: continue
        with lk: S.nv12 = nv12
        fc += 1

        y = np.frombuffer(nv12, dtype=np.uint8, count=W*H).reshape((H,W))
        gray = cv2.cvtColor(y, cv2.COLOR_GRAY2BGR)

        # E1: always live tracking
        with lk: e1r = tracker.track(gray)

        # E3: read cache (updated by MP thread ~5Hz)
        with lk: e3c = S.e3_cache

        # ---- Display at 30Hz ----
        now = time.time()
        if now - disp_time < 1./30: continue
        disp_time = now

        disp = gray.copy()
        n = e1r.keypoints.shape[0]

        # Green: E1 live
        for h in range(n):
            skel(disp, e1r.keypoints[h], (50,255,100), 2)

        # Blue: E3 MANO (from cache)
        if e3c and e3c['hands']:
            for hd in e3c['hands']:
                kp3 = proj3(hd['joints3d'], FX, FY, CX, CY)
                skel(disp, kp3, (255,100,50), 1)

        fps = fc/max(now-t0,0.001)
        cv2.rectangle(disp,(0,0),(W,62),(20,20,20),-1)
        cv2.putText(disp,"E3 {}FPS MP:{} h:{}".format(int(fps), S.done, n),
            (6,13),cv2.FONT_HERSHEY_SIMPLEX,0.35,(0,255,0),1)

        if e3c and e3c['hands']:
            h0 = e3c['hands'][0]; t3 = h0['trans']
            cv2.putText(disp,"3D:[{:.2f} {:.2f} {:.2f}]m d:{:.2f}m".format(*t3,h0['depth']),
                (6,28),cv2.FONT_HERSHEY_SIMPLEX,0.35,(200,200,200),1)
            ls = h0.get('opt_losses',{})
            if ls:
                cv2.putText(disp,"opt j2d={:.0f} sm={:.2f} dp={:.2f}".format(
                    ls.get('joints2d',0),ls.get('smooth',0),ls.get('depth',0)),
                    (6,46),cv2.FONT_HERSHEY_SIMPLEX,0.3,(255,200,100),1)

        cv2.imshow("E3-Hands", disp)
        if cv2.waitKey(1)&0xFF in (ord('q'),27): break

        if fc%90==0:
            j2d = 0; ok = "no_opt"
            if e3c and e3c['hands'] and e3c['hands'][0].get('opt_losses'):
                j2d = e3c['hands'][0]['opt_losses'].get('joints2d',0); ok = "opt"
            print("[E3] {}f {:.0f}FPS MP:{} h:{} {} j2d={:.0f}".format(
                fc, fps, S.done, n, ok, j2d), flush=True)

    S.run = False; cam.close(); ext.close(); e3.close(); cv2.destroyAllWindows()
    print("[E3] {}f {:.1f}s {:.0f}FPS".format(
        fc, time.time()-t0, fc/max(time.time()-t0,0.001)), flush=True)

main()
