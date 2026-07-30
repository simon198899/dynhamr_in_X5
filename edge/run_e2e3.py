#!/usr/bin/env python3
"""E1+E2+E3 pipeline — optical flow interpolation, multi-hand, wrist-anchored MANO.

Architecture:
  Render (60Hz): LK optical flow tracks 21 kps per hand → display
  MP thread: MediaPipe detect (3Hz) → E2 ONNX → calibrate trans to wrist → render MANO
  E3 thread: async optimizer refines trans+root (non-blocking)

Key fix: MANO trans is anchored to MediaPipe wrist 2D position (not E2 prediction),
eliminating the position misalignment entirely.
"""
import sys, os, time, threading, select as _sel
import numpy as np, cv2

_EDGE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_EDGE, "module_e1_perception"))
sys.path.insert(0, os.path.join(_EDGE, "module_e2_lifting"))
sys.path.insert(0, os.path.join(_EDGE, "module_e3_tracking"))
sys.path.insert(0, _EDGE)

from camera_capture import CameraCapture
from keypoint_2d import HandKeypointExtractor
from model import HandLiftingMLP
from online_optimizer import OnlineHandOptimizer
from kalman_3d import WristKalman6D
from dynhamr_shared import MANO, run_mano
import torch

W, H = 320, 320
FX, FY, CX, CY = 320., 320., 160., 160.
CONN = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),
        (10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),
        (18,19),(19,20),(5,9),(9,13),(13,17)]

LK_PARAMS = dict(winSize=(15,15), maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, 10, 0.03))


def proj3(pts):
    p = pts.reshape(-1,3); z = np.maximum(p[:,2:3], 0.01)
    return np.hstack([p[:,:1]*FX/z+CX, p[:,1:2]*FY/z+CY])


def skel(disp, kps, col, t=2):
    for i,j in CONN:
        a,b = kps[i],kps[j]
        if 0<a[0]<W and 0<a[1]<H and 0<b[0]<W and 0<b[1]<H:
            cv2.line(disp, tuple(a.astype(int)), tuple(b.astype(int)), col, t)


def wrist_anchor_trans(wrist_2d, depth):
    """Compute trans that places MANO wrist exactly at wrist_2d at given depth."""
    return np.array([
        (wrist_2d[0] - CX) * depth / FX,
        (wrist_2d[1] - CY) * depth / FY,
        depth,
    ], dtype=np.float32)


class FlowTracker:
    """Sparse optical flow tracker for 21 hand keypoints."""
    def __init__(self, hand_id=0):
        self.kps = None; self.gray_prev = None; self.lost = True
        self.mp_pending = False; self.mp_kps = None
        self.hand_id = hand_id
        self.is_right = 1

    def track(self, gray):
        with _flow_lock:
            pending = self.mp_pending
            if pending:
                self.mp_pending = False
                mp_kps = self.mp_kps.copy() if self.mp_kps is not None else None
            else:
                mp_kps = None

        if pending and mp_kps is not None:
            self.kps = mp_kps.astype(np.float32).reshape(-1,1,2)
            self.gray_prev = gray.copy(); self.lost = False
            return mp_kps, 'mp'

        if self.kps is None or self.gray_prev is None:
            return None, 'none'

        try:
            new_kps, status, _ = cv2.calcOpticalFlowPyrLK(
                self.gray_prev, gray, self.kps, None, **LK_PARAMS)
        except Exception:
            self.lost = True; return None, 'none'

        g = (status.ravel() > 0).sum()
        if g < 10: self.lost = True; return None, 'none'
        if g < 21: new_kps[status.ravel() == 0] = self.kps[status.ravel() == 0]

        self.kps = new_kps; self.gray_prev = gray.copy(); self.lost = False
        return new_kps.reshape(-1,2), 'lk'

    def set_mp_anchor(self, mp_keypoints, is_right=1):
        with _flow_lock:
            self.mp_kps = mp_keypoints.astype(np.float32).copy()
            self.mp_pending = True
        self.is_right = is_right

    @property
    def has_kps(self):
        return self.kps is not None

_flow_lock = threading.Lock()

# Colors for multiple hands
HAND_COLORS_MP = [(50,255,100), (255,255,50), (50,200,255)]
HAND_COLORS_MANO = [(255,140,50), (255,50,200), (50,255,255)]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--headless', action='store_true')
    ap.add_argument('--stream', type=int, default=0)
    args = ap.parse_args()

    print("=" * 55)
    print("E1+E2+E3 Pipeline (Multi-Hand + Wrist-Anchored)")
    print("=" * 55)

    # ── Init ──
    print("[INIT] Camera...", end=" ", flush=True)
    cam = CameraCapture(ai_width=W, ai_height=H); cam.open()
    print("OK")

    print("[INIT] MediaPipe...", end=" ", flush=True)
    ext = HandKeypointExtractor(max_num_hands=2, min_detection_confidence=0.5)
    ext.open()
    print("OK")

    print("[INIT] E2 ONNX...", end=" ", flush=True)
    import onnxruntime as ort
    e2 = ort.InferenceSession(
        os.path.join(_EDGE, "module_e2_lifting", "models", "e2_lifting.onnx"),
        providers=['CPUExecutionProvider'])
    print("OK")

    print("[INIT] MANO...", end=" ", flush=True)
    mano = MANO(model_path=os.path.join(_EDGE, "models"),
                is_rhand=True, num_pca_comps=45, flat_hand_mean=False,
                batch_size=1, pose2rot=True)
    # Per-hand Kalman filters + optimizers
    hand_state = {}  # hand_idx -> {"kf": WristKalman6D, "opt": OnlineHandOptimizer, "kf_ok": bool}
    def get_hand_state(idx):
        if idx not in hand_state:
            kf = WristKalman6D(dt=1./60)
            opt = OnlineHandOptimizer(mano, fx=FX, fy=FY, cx=CX, cy=CY,
                                      step_t=0.01, step_r=0.05, steps=3)
            hand_state[idx] = {"kf": kf, "opt": opt, "kf_ok": False}
        return hand_state[idx]
    print("OK")

    # ── Shared state ──
    lk = threading.Lock()
    class S: pass
    S = S()
    S.run = True; S.mp_count = 0
    S.nv12 = None
    S.caches = {}        # {hand_idx: MANO cache dict}
    S.stream_jpeg = None
    S.mp_latency_ms = 0

    # ── Flow trackers (up to MAX_HANDS) ──
    MAX_HANDS = 4
    trackers = [FlowTracker(i) for i in range(MAX_HANDS)]

    # ── HTTP MJPEG ──
    if args.stream > 0:
        import http.server, socketserver
        class MJPEGHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == '/':
                    self.send_response(200)
                    self.send_header('Content-type', 'text/html'); self.end_headers()
                    self.wfile.write(b'<html><body style="margin:0;background:#111">'
                                     b'<img src="/stream" style="width:100vw;max-width:640px">'
                                     b'</body></html>')
                elif self.path == '/stream':
                    self.send_response(200)
                    self.send_header('Content-type',
                                     'multipart/x-mixed-replace; boundary=frame')
                    self.end_headers()
                    while S.run:
                        with lk: jpg = S.stream_jpeg
                        if jpg:
                            try:
                                self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\n\r\n')
                                self.wfile.write(jpg + b'\r\n')
                            except: break
                        time.sleep(0.03)
        class TS(socketserver.ThreadingMixIn, http.server.HTTPServer):
            allow_reuse_address = True; daemon_threads = True
        threading.Thread(target=TS(('0.0.0.0', args.stream),
                                   MJPEGHandler).serve_forever, daemon=True).start()
        print(f"[STREAM] http://192.168.2.102:{args.stream}")

    # ── MP thread: detect → E2 → wrist-anchored MANO ──
    def mp_bg():
        while S.run:
            with lk: nv = S.nv12
            if nv is None: time.sleep(0.003); continue
            arr = np.frombuffer(nv, dtype=np.uint8).reshape((H+H//2, W))
            bgr = cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_NV12)
            try:
                t_detect = time.perf_counter()
                r = ext.detect(bgr); n_hands = r.keypoints.shape[0]
                if n_hands > 0 and S.mp_count < 5:
                    print(f"[MP DETECT#{S.mp_count}] hands={n_hands}", flush=True)
                new_caches = {}
                active_tracker_ids = set()

                for h in range(n_hands):
                    kp = r.keypoints[h]
                    is_r = 1 if (r.handedness and h < len(r.handedness)
                                 and r.handedness[h] == 'Right') else 0
                    hand_idx = h  # simple: index by detection order

                    # Feed to tracker
                    trackers[hand_idx].set_mp_anchor(kp, is_r)
                    active_tracker_ids.add(hand_idx)
                    st = get_hand_state(hand_idx)

                    # E2 inference
                    x = HandLiftingMLP.pack_input(kp[np.newaxis],
                        np.ones((1, 21), dtype=np.float32) * 0.8)
                    y = e2.run(['mano_params'], {'keypoints': x.astype(np.float32)})[0]
                    ti, ro, hp = HandLiftingMLP.unpack_output(y, as_numpy=True)
                    ti, ro, hp = ti[0].copy(), ro[0].copy(), hp[0].copy()

                    # ── Wrist anchoring: override trans with MP wrist position ──
                    depth_e2 = max(ti[2], 0.15)  # E2 predicted depth, floor 15cm
                    ti = wrist_anchor_trans(kp[0], depth_e2)

                    # Kalman
                    if not st["kf_ok"]:
                        st["kf"].init(ti); st["kf_ok"] = True
                    st["kf"].predict(1./60); st["kf"].update(ti)
                    trans_kf = st["kf"].position()

                    # Optimizer
                    opt = st["opt"]
                    if not opt._initialized: opt.set_init(ti, ro, hp)
                    else: opt.update_params(trans_kf, ro, hp)

                    # MANO forward (with wrist-anchored trans)
                    tt = torch.from_numpy(ti.reshape(1,1,3)).float()
                    rt = torch.from_numpy(ro.reshape(1,1,3)).float()
                    pt = torch.from_numpy(hp.reshape(1,1,45)).float()
                    rtensor = torch.tensor([[[float(is_r)]]])
                    j3d = run_mano(mano, tt, rt, pt, rtensor)['joints'][0,0].cpu().numpy()
                    err = np.sqrt(((proj3(j3d) - kp)**2).sum(axis=1)).mean()

                    new_caches[hand_idx] = {
                        'trans': ti, 'root_orient': ro, 'hand_pose': hp,
                        'joints3d': j3d, 'depth': depth_e2,
                        'reproj': err, 'is_right': is_r,
                        'opt_losses': {}, 'source': 'e2',
                    }

                with lk:
                    for hi in active_tracker_ids:
                        if hi in new_caches:
                            S.caches[hi] = new_caches[hi]

            except Exception as exc:
                if S.mp_count < 10:
                    import traceback
                    print(f"[MP ERROR#{S.mp_count}] {exc}", flush=True)
                    traceback.print_exc()
            S.mp_count += 1
            time.sleep(0.005)

    # ── E3 Optimizer thread (refines root_orient only; trans is wrist-anchored) ──
    _opt_queue = []; _opt_lock = threading.Lock()
    def opt_bg():
        while S.run:
            item = None
            with _opt_lock:
                if _opt_queue:
                    item = _opt_queue.pop(0)
            if item is None: time.sleep(0.05); continue
            hi, kp, is_r, depth_ref = item
            st = get_hand_state(hi)
            try:
                ores = st["opt"].optimize(kp, np.ones(21, dtype=np.float32)*0.8, is_r)
                if ores:
                    rf = ores['root_orient']; hf = ores['hand_pose']
                    # Always anchor wrist to MP, only use optimizer's root_orient
                    tf = wrist_anchor_trans(kp[0], max(depth_ref, 0.15))
                    tt = torch.from_numpy(tf.reshape(1,1,3)).float()
                    rt = torch.from_numpy(rf.reshape(1,1,3)).float()
                    pt = torch.from_numpy(hf.reshape(1,1,45)).float()
                    rtensor = torch.tensor([[[float(is_r)]]])
                    j3d = run_mano(mano, tt, rt, pt, rtensor)['joints'][0,0].cpu().numpy()
                    err = np.sqrt(((proj3(j3d) - kp)**2).sum(axis=1)).mean()
                    with lk:
                        S.caches[hi] = {
                            'trans': tf, 'root_orient': rf, 'hand_pose': hf,
                            'joints3d': j3d, 'depth': depth_ref,
                            'reproj': err, 'is_right': is_r,
                            'opt_losses': ores.get('losses', {}), 'source': 'e3_opt',
                        }
            except Exception: pass
            time.sleep(0.02)

    # ── Warmup ──
    print("[WARM] ...", end=" ", flush=True)
    nv12 = cam._cam.get_img(2, W, H)
    arr = np.frombuffer(nv12, dtype=np.uint8).reshape((H+H//2, W))
    bgr = cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_NV12)
    r = ext.detect(bgr)
    y_plane = np.frombuffer(nv12, dtype=np.uint8, count=W*H).reshape((H,W))
    for h in range(r.keypoints.shape[0]):
        is_r = 1 if (r.handedness and h < len(r.handedness) and r.handedness[h]=='Right') else 0
        trackers[h].set_mp_anchor(r.keypoints[h], is_r)
        trackers[h].track(y_plane)
    print("OK")

    threading.Thread(target=mp_bg, daemon=True).start()
    threading.Thread(target=opt_bg, daemon=True).start()

    # ── Display ──
    has_display = False
    if not args.headless:
        try:
            cv2.namedWindow("E2E3-Hands", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("E2E3-Hands", 960, 960)
            has_display = True
            print("[MODE] Display — 'q' to quit")
        except Exception:
            print("[WARN] No display")
    if not has_display:
        print("[MODE] Headless")

    do_stream = (args.stream > 0)
    fc = 0; t0 = time.time(); dt = 0; last_log = 0

    while True:
        t_cap = time.perf_counter()
        nv12 = cam._cam.get_img(2, W, H)
        if nv12 is None: continue
        fc += 1; now = time.time()

        y_plane = np.frombuffer(nv12, dtype=np.uint8, count=W*H).reshape((H,W))
        with lk: S.nv12 = nv12

        # Track all hands via optical flow
        tracked_hands = []
        for hi, tr in enumerate(trackers):
            kps, src = tr.track(y_plane)
            if kps is not None:
                tracked_hands.append((hi, kps, src, tr.is_right))

        with lk:
            caches = dict(S.caches)
            mp_count = S.mp_count
            mp_lat = S.mp_latency_ms

        # Render throttle
        render_fps = do_stream or has_display
        if render_fps and now - dt < 1./60:
            continue
        dt = now
        t_render = time.perf_counter()
        pipe_ms = (t_render - t_cap) * 1000
        fps = fc / max(now-t0, 0.001)

        disp = cv2.cvtColor(y_plane, cv2.COLOR_GRAY2BGR)

        # Draw tracked keypoints (green/MP or cyan/LK per hand)
        for i, (hi, kps2d, src, is_r) in enumerate(tracked_hands):
            ci = min(i, len(HAND_COLORS_MP)-1)
            col = HAND_COLORS_MP[ci] if src == 'mp' else (
                (100,255,200) if ci == 0 else (255,255,100))
            skel(disp, kps2d.reshape(-1,2), col, 2)

        # Draw MANO skeletons (wrist-anchored!)
        for hi, cache in sorted(caches.items()):
            ci = min(hi, len(HAND_COLORS_MANO)-1)
            kp3 = proj3(cache['joints3d'])
            skel(disp, kp3, HAND_COLORS_MANO[ci], 2)
            cv2.circle(disp, tuple(kp3[0].astype(int)), 4, (0,255,255), -1)

        # ── HUD ──
        cv2.rectangle(disp, (0,0), (W, 52), (20, 20, 20), -1)
        cv2.putText(disp, f"E2E3 {int(fps)}FPS  h:{len(tracked_hands)}  "
                    f"pipe:{pipe_ms:.0f}ms MP:{mp_lat:.0f}ms",
                    (6,14), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0,255,0), 1)
        if caches:
            c0 = next(iter(caches.values()))
            t3 = c0['trans']
            cv2.putText(disp, f"hand0: 3D=[{t3[0]:.2f},{t3[1]:.2f},{t3[2]:.2f}]m  "
                        f"err={c0['reproj']:.0f}px",
                        (6,30), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200,200,200), 1)
        cv2.putText(disp, "green=MP  cyan/blue=MANO(wrist-anchored)",
                    (6,46), cv2.FONT_HERSHEY_SIMPLEX, 0.25, (120,120,120), 1)

        if has_display:
            cv2.imshow("E2E3-Hands", disp)
            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                break

        if do_stream:
            _, jpg = cv2.imencode('.jpg', disp, [cv2.IMWRITE_JPEG_QUALITY, 65])
            with lk: S.stream_jpeg = jpg.tobytes()

        if now - last_log >= 2.0:
            last_log = now
            cv2.imwrite("/tmp/e2e3_frame.jpg", disp, [cv2.IMWRITE_JPEG_QUALITY, 85])
            minfo = f"[E2E3] {fc}f {fps:.0f}FPS MP:{mp_count} hands:{len(tracked_hands)}"
            if caches:
                c0 = next(iter(caches.values()))
                minfo += f" err={c0['reproj']:.0f}px"
            print(minfo, flush=True)

        if not has_display:
            if _sel.select([sys.stdin], [], [], 0)[0]:
                if sys.stdin.read(1) in ('q', '\x1b'):
                    break

    S.run = False
    cam.close(); ext.close(); cv2.destroyAllWindows()
    print(f"\nDone: {fc}f in {time.time()-t0:.1f}s", flush=True)


if __name__ == '__main__':
    main()
