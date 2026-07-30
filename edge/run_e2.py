#!/usr/bin/env python3
"""E1+E2+E3 integrated: MediaPipe kps → E2 MLP → Kalman → MANO forward."""
import sys,os,time,threading
import numpy as np,cv2

sys.path.insert(0,"/app/dynhamr/module_e1_perception")
sys.path.insert(0,"/app/dynhamr")
sys.path.insert(0,"/app/dynhamr/module_e2_lifting")
sys.path.insert(0,"/app/dynhamr/module_e3_tracking")

from camera_capture import CameraCapture
from keypoint_2d import HandKeypointExtractor
from module_e2_lifting import E2Predictor
from dynhamr_shared import MANO,run_mano
import torch
from module_e3_tracking.kalman_3d import WristKalman6D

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
    cam=CameraCapture(ai_width=W,ai_height=H);cam.open()
    ext=HandKeypointExtractor(max_num_hands=2,min_detection_confidence=0.5);ext.open()

    # E2 predictor
    e2_model="/app/dynhamr/module_e2_lifting/models/e2_lifting.pth"
    if os.path.exists(e2_model):
        print("Loading E2 model:",e2_model)
        e2=E2Predictor(e2_model,backend='torch')
    else:
        print("E2 model not found at",e2_model,"— using IK fallback")
        e2=None

    # MANO + Kalman
    mano=MANO(model_path="/app/dynhamr/models",is_rhand=True,
              num_pca_comps=45,flat_hand_mean=False,batch_size=30,pose2rot=True)
    kf=WristKalman6D(dt=1./60);kf_ok=False

    lk=threading.Lock()
    class S:pass
    S=S();S.run=True;S.nv12=None;S.mp_count=0;S.cache=None;S.kps_2d=np.zeros((0,21,2),dtype=np.float32)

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
                if n>0:
                    kp=r.keypoints[0];kpc=r.keypoints_conf[0]
                    if kpc.max()<0.01:kpc=np.ones(21,dtype=np.float32)
                    is_r=1 if(r.handedness and r.handedness[0]=='Right')else 0

                    # E2: MLP predicts MANO params from 2D keypoints
                    if e2 is not None:
                        params=e2.predict(kp,kpc)
                        ti,ro,hp=params['trans'],params['root_orient'],params['hand_pose']
                    else:
                        # IK fallback
                        from module_e3_tracking.ik_solver import compute_mano_params
                        if r.world_landmarks is not None:
                            params=compute_mano_params(r.world_landmarks[0],kp,W,H,FX,FY,CX,CY)
                            ti,ro,hp=params['trans'],params['root_orient'],params['hand_pose']
                        else:
                            ti=np.zeros(3,dtype=np.float32);ro=np.zeros(3,dtype=np.float32)
                            hp=np.zeros(45,dtype=np.float32)

                    # Depth from bbox (same as before)
                    from module_e3_tracking.depth_estimator import estimate_hand_bbox_2d,depth_from_bbox,estimate_trans
                    bb=estimate_hand_bbox_2d(kp);d=depth_from_bbox(bb,FX)
                    ti_bbox=estimate_trans(kp[0],d,FX,FY,CX,CY)
                    ti[2]=ti_bbox[2]  # use bbox-based depth (more stable)

                    if not kf_ok:kf.init(ti);kf_ok=True
                    kf.predict(1./60);kf.update(ti)
                    trans=kf.position()

                    tt=torch.from_numpy(trans.reshape(1,1,3)).float()
                    rt=torch.from_numpy(ro.reshape(1,1,3)).float()
                    pt=torch.from_numpy(hp.reshape(1,1,45)).float()
                    j3d=run_mano(mano,tt,rt,pt,torch.tensor([[float(is_r)]]))['joints'][0,0].numpy()
                    err=np.sqrt(((proj3(j3d)-kp)**2).sum(axis=1)).mean()

                    with lk:
                        S.kps_2d=kp.copy().reshape(1,21,2)
                        S.cache={'trans':trans,'root_orient':ro,'hand_pose':hp,
                            'joints3d':j3d,'depth':d,'reproj':err}
                S.mp_count+=1
            except Exception as exc:
                pass
            time.sleep(0.15)

    # Warmup
    nv12=cam._cam.get_img(2,W,H)
    arr=np.frombuffer(nv12,dtype=np.uint8).reshape((H+H//2,W))
    bgr=cv2.cvtColor(arr,cv2.COLOR_YUV2BGR_NV12)
    ext.detect(bgr)
    threading.Thread(target=mp_bg,daemon=True).start()

    cv2.namedWindow("E2-Lifting",cv2.WINDOW_NORMAL);cv2.resizeWindow("E2-Lifting",960,960)
    fc=0;t0=time.time();dt=0

    while True:
        nv12=cam._cam.get_img(2,W,H)
        if nv12 is None:continue;fc+=1
        with lk:S.nv12=nv12
        y=np.frombuffer(nv12,dtype=np.uint8,count=W*H).reshape((H,W))
        gray=cv2.cvtColor(y,cv2.COLOR_GRAY2BGR)
        with lk:kps_2d=S.kps_2d.copy();cache=S.cache

        now=time.time()
        if now-dt<1./30:continue
        dt=now;fps=fc/max(now-t0,0.001);n=kps_2d.shape[0]

        disp=gray.copy()
        for h in range(n):skel(disp,kps_2d[h],(50,255,100),2)
        if cache:skel(disp,proj3(cache['joints3d']),(255,120,50),2)

        cv2.rectangle(disp,(0,0),(W,60),(20,20,20),-1)
        cv2.putText(disp,"E2 {}FPS MP:{} h:{}".format(int(fps),S.mp_count,n),
            (6,14),cv2.FONT_HERSHEY_SIMPLEX,0.35,(0,255,0),1)
        if cache:
            cv2.putText(disp,"3D:[{:.2f} {:.2f} {:.2f}]m r:{:.0f}px".format(
                cache['trans'][0],cache['trans'][1],cache['trans'][2],cache['reproj']),
                (6,30),cv2.FONT_HERSHEY_SIMPLEX,0.35,(200,200,200),1)
            hp=cache['hand_pose']
            cv2.putText(disp,"hp:{:.2f}  green=MP  blue=MANO".format(np.linalg.norm(hp)),
                (6,48),cv2.FONT_HERSHEY_SIMPLEX,0.3,(128,128,128),1)

        cv2.imshow("E2-Lifting",disp)
        if cv2.waitKey(1)&0xFF in(ord('q'),27):break

    S.run=False;cam.close();ext.close();cv2.destroyAllWindows()

main()
