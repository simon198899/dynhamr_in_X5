#!/usr/bin/env python3
"""E3 single-thread: camera → track → (every 15f) MP+optimize → display."""
import sys, os, time
import numpy as np, cv2

sys.path.insert(0, "/app/dynhamr/module_e1_perception")
sys.path.insert(0, "/app/dynhamr/module_e3_tracking")
sys.path.insert(0, "/app/dynhamr")

W, H = 320, 320; FX, FY, CX, CY = 320., 320., 160., 160.
CONN = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),
        (10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),
        (18,19),(19,20),(5,9),(9,13),(13,17)]

def proj3(pts):
    p=pts.reshape(-1,3); z=np.maximum(p[:,2:3],0.01)
    return np.hstack([p[:,:1]*FX/z+CX, p[:,1:2]*FY/z+CY])

def skel(disp,kps,col,t=2):
    for i,j in CONN:
        a,b=kps[i],kps[j]
        if 0<a[0]<W and 0<a[1]<H and 0<b[0]<W and 0<b[1]<H:
            cv2.line(disp,tuple(a.astype(int)),tuple(b.astype(int)),col,t)

def main():
    from camera_capture import CameraCapture
    cam = CameraCapture(ai_width=W, ai_height=H); cam.open()

    from keypoint_2d import HandKeypointExtractor, HandTrackerSimple
    ext = HandKeypointExtractor(max_num_hands=2,min_detection_confidence=0.5); ext.open()
    tracker = HandTrackerSimple()

    from dynhamr_shared import MANO
    mano = MANO(model_path="/app/dynhamr/models",is_rhand=True,
                num_pca_comps=45,flat_hand_mean=False,batch_size=1,pose2rot=True)

    from online_optimizer import OnlineHandOptimizer
    from depth_estimator import (estimate_hand_bbox_2d,depth_from_bbox,estimate_trans,
                                  estimate_root_orient_from_palm)
    opt = OnlineHandOptimizer(mano,FX,FY,CX,CY,lr=0.005,steps=3,eps=0.002)

    # Warmup MP
    nv12 = cam._cam.get_img(2,W,H)
    arr=np.frombuffer(nv12,dtype=np.uint8).reshape((H+H//2,W))
    r=ext.detect(cv2.cvtColor(arr,cv2.COLOR_YUV2BGR_NV12))
    tracker.update(cv2.cvtColor(arr,cv2.COLOR_YUV2BGR_NV12),r)

    cv2.namedWindow("E3",cv2.WINDOW_NORMAL); cv2.resizeWindow("E3",960,960)
    fc=0; t0=time.time(); dt=0
    mp_count=0; e3_cache=None; optim_ms=0
    MP_EVERY=12  # run MP every 12 frames (~0.2s at 60FPS)

    while True:
        nv12=cam._cam.get_img(2,W,H)
        if nv12 is None: continue; fc+=1

        # Fast: grayscale for tracking + display
        y=np.frombuffer(nv12,dtype=np.uint8,count=W*H).reshape((H,W))
        gray=cv2.cvtColor(y,cv2.COLOR_GRAY2BGR)
        e1r=tracker.track(gray)

        # Every N frames: run MP + optimizer (blocking ~200ms, but only 5Hz)
        if fc % MP_EVERY == 0:
            arr=np.frombuffer(nv12,dtype=np.uint8).reshape((H+H//2,W))
            bgr=cv2.cvtColor(arr,cv2.COLOR_YUV2BGR_NV12)
            r=ext.detect(bgr)
            tracker.update(bgr,r)
            mp_count+=1

            n=r.keypoints.shape[0]; wl_ok=r.world_landmarks is not None
            if n>0 and wl_ok:
                kp=r.keypoints[0]; kpc=r.keypoints_conf[0]; wl=r.world_landmarks[0]
                if kpc.max() < 0.01: kpc = np.ones(21, dtype=np.float32)
                is_r=1 if (r.handedness and r.handedness[0]=='Right') else 0

                bb=estimate_hand_bbox_2d(kp); d=depth_from_bbox(bb,FX)
                ti=estimate_trans(kp[0],d,FX,FY,CX,CY)
                ro=estimate_root_orient_from_palm(wl)
                if ro is None: ro=np.zeros(3,dtype=np.float32)

                if not opt._initialized: opt.set_init(ti,ro,np.zeros(45,dtype=np.float32))
                else: opt.update_params(ti,ro,np.zeros(45,dtype=np.float32))

                t_opt0=time.time()
                res=opt.optimize(kp,kpc,is_r)
                optim_ms=(time.time()-t_opt0)*1000

                j3d=res['joints3d']; ls=res['losses']
                e3_cache={'trans':res['trans'],'root_orient':res['root_orient'],
                    'joints3d':j3d,'depth':d,'t_init':ti,'ro_init':ro,'losses':ls,
                    'opt_ms':optim_ms,'err_px':ls['reproj_mean']}
                print("[E3] opt:{:.0f}ms j2d={:.0f} err={:.0f}px cf=[{:.2f}-{:.2f}] se=[{:.0f}-{:.0f}]".format(
                    optim_ms,ls['joints2d'],ls['reproj_mean'],
                    ls.get('conf_min',-1),ls.get('conf_max',-1),
                    ls.get('se_min',-1),ls.get('se_max',-1)),flush=True)

        now=time.time()
        if now-dt<1./30: continue
        dt=now; fps=fc/max(now-t0,0.001); n=e1r.keypoints.shape[0]

        disp=gray.copy()
        for h in range(n): skel(disp,e1r.keypoints[h],(50,255,100),2)

        if e3_cache:
            skel(disp,proj3(e3_cache['joints3d']),(255,120,50),2)
            # Yellow dots: pre-opt
            import torch
            from dynhamr_shared.utils import run_mano
            tt=torch.from_numpy(e3_cache['t_init'].reshape(1,1,3)).float()
            rt=torch.from_numpy(e3_cache['ro_init'].reshape(1,1,3)).float()
            jr=run_mano(mano,tt,rt,torch.zeros(1,1,45),torch.tensor([[1.]]))['joints'][0,0].numpy()
            for p in proj3(jr):
                pi=tuple(p.astype(int))
                if 0<pi[0]<W and 0<pi[1]<H: cv2.circle(disp,pi,2,(0,220,255),-1)

        cv2.rectangle(disp,(0,0),(W,80),(20,20,20),-1)
        cv2.putText(disp,"{}FPS MP:{} h:{}".format(int(fps),mp_count,n),
            (6,12),cv2.FONT_HERSHEY_SIMPLEX,0.3,(0,255,0),1)
        if e3_cache:
            t3=e3_cache['trans']; d=e3_cache['depth']; ls=e3_cache['losses']
            cv2.putText(disp,"3D:[{:.2f} {:.2f} {:.2f}] d:{:.2f}".format(*t3,d),
                (6,26),cv2.FONT_HERSHEY_SIMPLEX,0.3,(200,200,200),1)
            cv2.putText(disp,"opt:{:.0f}ms j2d={:.0f} err:{:.0f}->{:.0f}px".format(
                optim_ms,ls['joints2d'],
                ls.get('initial_err',0),ls.get('final_err',0)),
                (6,40),cv2.FONT_HERSHEY_SIMPLEX,0.3,(255,200,100),1)
            cv2.putText(disp,"green=2D  blue=MANOopt  yellow=preopt",
                (6,58),cv2.FONT_HERSHEY_SIMPLEX,0.25,(128,128,128),1)

        cv2.imshow("E3",disp)
        if cv2.waitKey(1)&0xFF in (ord('q'),27): break

    cam.close(); ext.close(); cv2.destroyAllWindows()

main()
