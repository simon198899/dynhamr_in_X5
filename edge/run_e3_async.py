#!/usr/bin/env python3
"""E3 async: main=60FPS display, BG=MP+optimizer. 流畅不掉帧."""
import sys,os,time,threading
import numpy as np,cv2

sys.path.insert(0,"/app/dynhamr/module_e1_perception")
sys.path.insert(0,"/app/dynhamr/module_e3_tracking")
sys.path.insert(0,"/app/dynhamr")

W,H=320,320; FX,FY,CX,CY=320.,320.,160.,160.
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
    cam=CameraCapture(ai_width=W,ai_height=H); cam.open()
    from keypoint_2d import HandKeypointExtractor,HandTrackerSimple
    ext=HandKeypointExtractor(max_num_hands=2,min_detection_confidence=0.5); ext.open()
    tracker=HandTrackerSimple()

    from dynhamr_shared import MANO
    mano=MANO(model_path="/app/dynhamr/models",is_rhand=True,
              num_pca_comps=45,flat_hand_mean=False,batch_size=1,pose2rot=True)
    from online_optimizer import OnlineHandOptimizer
    from depth_estimator import estimate_hand_bbox_2d,depth_from_bbox,estimate_trans,estimate_root_orient_from_palm
    opt=OnlineHandOptimizer(mano,FX,FY,CX,CY,lr=0.005,steps=3,eps=0.002)

    # ---- Shared state: main thread writes nv12, BG reads it ----
    lk=threading.Lock()
    class S:pass
    S=S(); S.run=True; S.nv12=None; S.mp_count=0; S.cache=None; S.optim_ms=0

    def mp_bg():
        """Background: reads shared NV12 → MP detect → optimize → update cache."""
        while S.run:
            with lk: nv=S.nv12
            if nv is None: time.sleep(0.01); continue

            arr=np.frombuffer(nv,dtype=np.uint8).reshape((H+H//2,W))
            bgr=cv2.cvtColor(arr,cv2.COLOR_YUV2BGR_NV12)

            try:
                r=ext.detect(bgr)
                with lk: tracker.update(bgr,r)
                n=r.keypoints.shape[0]; wl_ok=r.world_landmarks is not None
                if n>0 and wl_ok:
                    kp=r.keypoints[0];kpc=r.keypoints_conf[0];wl=r.world_landmarks[0]
                    if kpc.max()<0.01: kpc=np.ones(21,dtype=np.float32)
                    is_r=1 if(r.handedness and r.handedness[0]=='Right')else 0

                    bb=estimate_hand_bbox_2d(kp);d=depth_from_bbox(bb,FX)
                    ti=estimate_trans(kp[0],d,FX,FY,CX,CY)
                    ro=estimate_root_orient_from_palm(wl)
                    if ro is None:ro=np.zeros(3,dtype=np.float32)

                    if not opt._initialized: opt.set_init(ti,ro,np.zeros(45,dtype=np.float32))
                    else: opt.update_params(ti,ro,np.zeros(45,dtype=np.float32))

                    t0=time.time()
                    res=opt.optimize(kp,kpc,is_r)
                    optim_ms=(time.time()-t0)*1000

                    j3d=res['joints3d'];ls=res['losses']
                    with lk:
                        S.cache={'trans':res['trans'],'root_orient':res['root_orient'],
                            'joints3d':j3d,'depth':d,'t_init':ti,'ro_init':ro,
                            'losses':ls,'optim_ms':optim_ms,'err_px':ls['reproj_mean']}
                        S.optim_ms=optim_ms
                    print("[BG] opt:{:.0f}ms j2d={:.0f} err:{:.0f}px".format(
                        optim_ms,ls['joints2d'],ls['reproj_mean']),flush=True)
                S.mp_count+=1
            except Exception as e:
                print("[BG] error: {}".format(e),flush=True)
            time.sleep(0.18)  # ~5Hz

    # Warmup
    nv12=cam._cam.get_img(2,W,H)
    arr=np.frombuffer(nv12,dtype=np.uint8).reshape((H+H//2,W))
    bgr=cv2.cvtColor(arr,cv2.COLOR_YUV2BGR_NV12)
    r=ext.detect(bgr);tracker.update(bgr,r)

    threading.Thread(target=mp_bg,daemon=True).start()

    cv2.namedWindow("E3",cv2.WINDOW_NORMAL);cv2.resizeWindow("E3",960,960)
    fc=0;t0=time.time();dt=0

    while True:
        nv12=cam._cam.get_img(2,W,H)
        if nv12 is None:continue
        fc+=1

        # Share NV12 with BG thread
        with lk:S.nv12=nv12

        # Fast grayscale for tracking + display
        y=np.frombuffer(nv12,dtype=np.uint8,count=W*H).reshape((H,W))
        gray=cv2.cvtColor(y,cv2.COLOR_GRAY2BGR)

        with lk:
            e1r=tracker.track(gray)
            cache=S.cache;optim_ms=S.optim_ms

        # Display at 30Hz
        now=time.time()
        if now-dt<1./30:continue
        dt=now;fps=fc/max(now-t0,0.001);n=e1r.keypoints.shape[0]

        disp=gray.copy()
        for h in range(n):skel(disp,e1r.keypoints[h],(50,255,100),2)

        if cache:
            skel(disp,proj3(cache['joints3d']),(255,120,50),2)
            # Yellow dots: pre-opt estimate
            import torch;from dynhamr_shared.utils import run_mano
            tt=torch.from_numpy(cache['t_init'].reshape(1,1,3)).float()
            rt=torch.from_numpy(cache['ro_init'].reshape(1,1,3)).float()
            jr=run_mano(mano,tt,rt,torch.zeros(1,1,45),torch.tensor([[1.]]))['joints'][0,0].numpy()
            for p in proj3(jr):
                pi=tuple(p.astype(int))
                if 0<pi[0]<W and 0<pi[1]<H:cv2.circle(disp,pi,2,(0,220,255),-1)

        cv2.rectangle(disp,(0,0),(W,80),(20,20,20),-1)
        cv2.putText(disp,"{}FPS MP:{} h:{}".format(int(fps),S.mp_count,n),
            (6,12),cv2.FONT_HERSHEY_SIMPLEX,0.3,(0,255,0),1)
        if cache:
            t3=cache['trans'];d=cache['depth'];ls=cache['losses']
            cv2.putText(disp,"3D:[{:.2f} {:.2f} {:.2f}] d:{:.2f}".format(*t3,d),
                (6,25),cv2.FONT_HERSHEY_SIMPLEX,0.3,(200,200,200),1)
            cv2.putText(disp,"opt:{:.0f}ms j2d={:.0f} err:{:.0f}->{:.0f}px".format(
                optim_ms,ls['joints2d'],ls.get('initial_err',0),ls.get('final_err',0)),
                (6,38),cv2.FONT_HERSHEY_SIMPLEX,0.3,(255,200,100),1)
            cv2.putText(disp,"green=2D  blue=MANOopt  yellow=preopt",
                (6,55),cv2.FONT_HERSHEY_SIMPLEX,0.25,(128,128,128),1)

        cv2.imshow("E3",disp)
        if cv2.waitKey(1)&0xFF in(ord('q'),27):break

    S.run=False;cam.close();ext.close();cv2.destroyAllWindows()

main()
