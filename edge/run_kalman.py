#!/usr/bin/env python3
"""E3 Kalman: 60FPS main loop, BG thread runs MP → Kalman → MANO every ~150ms.

Green skeleton: MP-detected keypoints (overwritten when fresh MP result arrives)
Blue skeleton:  MANO 3D joints → reprojected to 2D
"""
import sys,os,time,threading
import numpy as np,cv2

sys.path.insert(0,"/app/dynhamr/module_e1_perception")
sys.path.insert(0,"/app/dynhamr")

W,H=320,320;FX,FY,CX,CY=320.,320.,160.,160.
CONN=[(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),
      (10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),
      (18,19),(19,20),(5,9),(9,13),(13,17)]

def proj3(pts):
    p=pts.reshape(-1,3);z=np.maximum(p[:,2:3],0.01)
    return np.hstack([p[:,:1]*FX/z+CX,p[:,1:2]*FY/z+CY])

def skel(disp,kps,col,t=2):
    for i,j in CONN:
        a,b=kps[i],kps[j]
        if 0<a[0]<W and 0<a[1]<H and 0<b[0]<W and 0<b[1]<H:
            cv2.line(disp,tuple(a.astype(int)),tuple(b.astype(int)),col,t)

def main():
    from camera_capture import CameraCapture
    cam=CameraCapture(ai_width=W,ai_height=H);cam.open()

    from keypoint_2d import HandKeypointExtractor,HandTrackerSimple
    ext=HandKeypointExtractor(max_num_hands=2,min_detection_confidence=0.5);ext.open()
    tracker=HandTrackerSimple()

    from dynhamr_shared import MANO,run_mano
    import torch
    mano=MANO(model_path="/app/dynhamr/models",is_rhand=True,
              num_pca_comps=45,flat_hand_mean=False,batch_size=30,pose2rot=True)

    from module_e3_tracking.kalman_3d import WristKalman6D
    from module_e3_tracking.depth_estimator import estimate_hand_bbox_2d,depth_from_bbox,estimate_trans,estimate_root_orient_from_palm

    lk=threading.Lock()
    class S:pass
    S=S();S.run=True;S.nv12=None;S.mp_count=0;S.cache=None
    S.fresh_kps_2d=None  # (21,2) — set by BG when MP returns new keypoints

    kf=WristKalman6D(dt=1./60);kf_ok=False

    def mp_bg():
        nonlocal kf_ok
        while S.run:
            with lk:nv=S.nv12
            if nv is None:time.sleep(0.005);continue

            arr=np.frombuffer(nv,dtype=np.uint8).reshape((H+H//2,W))
            bgr=cv2.cvtColor(arr,cv2.COLOR_YUV2BGR_NV12)

            try:
                r=ext.detect(bgr)
                n=r.keypoints.shape[0]
                if n>0 and r.world_landmarks is not None:
                    kp=r.keypoints[0];wl=r.world_landmarks[0]
                    is_r=1 if(r.handedness and r.handedness[0]=='Right')else 0

                    bb=estimate_hand_bbox_2d(kp);d=depth_from_bbox(bb,FX)
                    ti=estimate_trans(kp[0],d,FX,FY,CX,CY)
                    if not kf_ok:kf.init(ti);kf_ok=True
                    kf.predict(1./60);kf.update(ti)
                    trans=kf.position()

                    ro=estimate_root_orient_from_palm(wl)
                    if ro is None:ro=np.zeros(3,dtype=np.float32)

                    tt=torch.from_numpy(trans.reshape(1,1,3)).float()
                    rt=torch.from_numpy(ro.reshape(1,1,3)).float()
                    pt=torch.zeros(1,1,45)
                    j3d=run_mano(mano,tt,rt,pt,torch.tensor([[float(is_r)]]))['joints'][0,0].numpy()
                    err=np.sqrt(((proj3(j3d)-kp)**2).sum(axis=1)).mean()

                    with lk:
                        # Feed MP result to tracker so optical flow has correct reference
                        tracker.update(bgr,r)
                        # Also store raw keypoints for immediate display (no ghosting)
                        S.fresh_kps_2d=kp.copy().reshape(1,21,2)
                        S.cache={'trans':trans,'root_orient':ro,
                            'joints3d':j3d,'depth':d,'reproj':err}
                S.mp_count+=1
            except Exception as exc:
                pass
            time.sleep(0.15)

    # Warmup
    nv12=cam._cam.get_img(2,W,H)
    arr=np.frombuffer(nv12,dtype=np.uint8).reshape((H+H//2,W))
    bgr=cv2.cvtColor(arr,cv2.COLOR_YUV2BGR_NV12)
    r=ext.detect(bgr);tracker.update(bgr,r)
    threading.Thread(target=mp_bg,daemon=True).start()

    cv2.namedWindow("E3-Kalman",cv2.WINDOW_NORMAL);cv2.resizeWindow("E3-Kalman",960,960)
    fc=0;t0=time.time();dt=0

    while True:
        nv12=cam._cam.get_img(2,W,H)
        if nv12 is None:continue;fc+=1
        with lk:S.nv12=nv12

        y=np.frombuffer(nv12,dtype=np.uint8,count=W*H).reshape((H,W))
        gray=cv2.cvtColor(y,cv2.COLOR_GRAY2BGR)

        # Green skeleton: use fresh MP keypoints by default, optical flow as fallback
        e1r=tracker.track(gray)
        with lk:
            if S.fresh_kps_2d is not None:
                e1r.keypoints=S.fresh_kps_2d.copy()
                S.fresh_kps_2d=None
            cache=S.cache

        now=time.time()
        if now-dt<1./30:continue
        dt=now;fps=fc/max(now-t0,0.001);n=e1r.keypoints.shape[0]

        disp=gray.copy()
        for h in range(n):skel(disp,e1r.keypoints[h],(50,255,100),2)
        if cache:skel(disp,proj3(cache['joints3d']),(255,120,50),2)

        cv2.rectangle(disp,(0,0),(W,48),(20,20,20),-1)
        cv2.putText(disp,"E3 {}FPS MP:{} h:{}".format(int(fps),S.mp_count,n),
            (6,14),cv2.FONT_HERSHEY_SIMPLEX,0.35,(0,255,0),1)
        if cache:
            cv2.putText(disp,"3D:[{:.2f} {:.2f} {:.2f}]m r:{:.0f}px".format(
                cache['trans'][0],cache['trans'][1],cache['trans'][2],cache['reproj']),
                (6,30),cv2.FONT_HERSHEY_SIMPLEX,0.35,(200,200,200),1)

        cv2.imshow("E3-Kalman",disp)
        if cv2.waitKey(1)&0xFF in(ord('q'),27):break

    S.run=False;cam.close();ext.close();cv2.destroyAllWindows()

main()
