#!/usr/bin/env python3
"""Quick snapshot: capture hand frame, run E1+E2+E3, save annotated image."""
import sys, os, numpy as np, cv2

sys.path.insert(0, "/app/dynhamr/module_e1_perception")
sys.path.insert(0, "/app/dynhamr/module_e2_lifting")
sys.path.insert(0, "/app/dynhamr/module_e3_tracking")
sys.path.insert(0, "/app/dynhamr")

from camera_capture import CameraCapture
from keypoint_2d import HandKeypointExtractor
from model import HandLiftingMLP
from online_optimizer import OnlineHandOptimizer
from dynhamr_shared import MANO, run_mano
import onnxruntime as ort
import torch

W, H = 320, 320
FX, FY, CX, CY = 320., 320., 160., 160.
CONN = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),
        (10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),
        (18,19),(19,20),(5,9),(9,13),(13,17)]

def skel(disp, kps, col, t=2):
    for i,j in CONN:
        a,b = kps[i],kps[j]
        if 0<a[0]<W and 0<a[1]<H and 0<b[0]<W and 0<b[1]<H:
            cv2.line(disp, tuple(a.astype(int)), tuple(b.astype(int)), col, t)

print("[Init] Camera...", flush=True)
cam = CameraCapture(ai_width=W, ai_height=H); cam.open()

print("[Init] MediaPipe...", flush=True)
ext = HandKeypointExtractor(max_num_hands=2, min_detection_confidence=0.5)
ext.open()

print("[Init] MANO...", flush=True)
mano = MANO(model_path="/app/dynhamr/models", is_rhand=True,
            num_pca_comps=45, flat_hand_mean=False, batch_size=1, pose2rot=True)

print("[Init] ONNX E2...", flush=True)
e2 = ort.InferenceSession("/app/dynhamr/module_e2_lifting/models/e2_lifting.onnx",
                           providers=['CPUExecutionProvider'])

print("[Init] Optimizer...", flush=True)
opt = OnlineHandOptimizer(mano, fx=FX, fy=FY, cx=CX, cy=CY,
                          step_t=0.01, step_r=0.05, steps=3)

# Try multiple frames until we find a hand
print("[Capture] Trying up to 30 frames...", flush=True)
best_disp = None
best_n = 0
final_info = ""

for attempt in range(30):
    nv12 = cam._cam.get_img(2, W, H)
    if nv12 is None:
        continue
    arr = np.frombuffer(nv12, dtype=np.uint8).reshape((H+H//2, W))
    bgr = cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_NV12)
    r = ext.detect(bgr)
    n = r.keypoints.shape[0]

    if n == 0:
        continue  # skip frames without hand

    if n > 0 and attempt > best_n:
        best_n = n
        kp = r.keypoints[0]
        is_r = 1 if (r.handedness and r.handedness[0] == 'Right') else 0

        # E2
        x = HandLiftingMLP.pack_input(kp[np.newaxis],
                                       np.ones((1, 21), dtype=np.float32) * 0.8)
        y = e2.run(['mano_params'], {'keypoints': x.astype(np.float32)})[0]
        ti, ro, hp = HandLiftingMLP.unpack_output(y, as_numpy=True)
        ti, ro, hp = ti[0], ro[0], hp[0]

        # E3
        if not opt._initialized:
            opt.set_init(ti, ro, hp)
        else:
            opt.update_params(ti, ro, hp)
        ores = opt.optimize(kp, np.ones(21, dtype=np.float32) * 0.8, is_r)
        tf, rf, hf = ti, ro, hp
        if ores:
            tf = ores['trans']; rf = ores['root_orient']; hf = ores['hand_pose']

        # MANO forward
        tt = torch.from_numpy(tf.reshape(1,1,3)).float()
        rt = torch.from_numpy(rf.reshape(1,1,3)).float()
        pt = torch.from_numpy(hf.reshape(1,1,45)).float()
        rtensor = torch.tensor([[[float(is_r)]]])
        j3d = run_mano(mano, tt, rt, pt, rtensor)['joints'][0,0].cpu().numpy()

        zz = np.maximum(j3d[:,2:3], 0.01)
        kp3 = np.hstack([j3d[:,:1]*FX/zz+CX, j3d[:,1:2]*FY/zz+CY])
        err = np.sqrt(((kp3-kp)**2).sum(axis=1)).mean()

        # Render
        disp = bgr.copy()

        # Green: E1 keypoints
        skel(disp, kp, (50, 255, 100), 2)
        # Orange: E2+E3 MANO joints
        skel(disp, kp3, (255, 140, 50), 2)
        # Red dot: wrist
        cv2.circle(disp, tuple(kp3[0].astype(int)), 5, (50, 50, 255), -1)

        # HUD
        cv2.rectangle(disp, (0,0), (W, 72), (20, 20, 20), -1)
        cv2.putText(disp, "E2E3: green=MP(E1)  orange=MANO(E2+E3)",
                    (6,14), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0,255,0), 1)
        cv2.putText(disp, f"3D=[{tf[0]:.2f} {tf[1]:.2f} {tf[2]:.2f}]m  err={err:.0f}px",
                    (6,30), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200,200,200), 1)
        if ores:
            ol = ores['losses']
            cv2.putText(disp, f"opt: {ol['initial_err']:.0f} -> {ol['final_err']:.0f}px "
                        f"({ol['reduction_pct']:.0f}%)",
                        (6,48), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200,180,100), 1)
        cv2.putText(disp, f"hp_norm={np.linalg.norm(hp):.2f}",
                    (6,64), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (150,150,150), 1)

        best_disp = disp
        final_info = f"hands={n} 3D=[{tf[0]:.2f},{tf[1]:.2f},{tf[2]:.2f}]m err={err:.0f}px"
        print(f"[Frame {attempt}] {final_info}", flush=True)

    if n > 0 and attempt >= 5:
        break  # got enough hand frames

# Save
out_path = "/tmp/e2e3_cap.jpg"
if best_disp is not None:
    cv2.imwrite(out_path, best_disp, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"SAVED: {final_info} ({os.path.getsize(out_path)} bytes)")
else:
    # Save raw frame as fallback
    cv2.imwrite(out_path, bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"SAVED_FALLBACK: no hand detected ({os.path.getsize(out_path)} bytes)")

cam.close(); ext.close()
