"""Generate synthetic training data once, save to disk for fast training."""
import sys,os,time,argparse
import numpy as np
import torch
sys.path.insert(0,os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dynhamr_shared import MANO,run_mano
from model import HandLiftingMLP

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--samples',type=int,default=20000)
    p.add_argument('--output',default='/app/dynhamr/module_e2_lifting/models/train_data.npz')
    p.add_argument('--fx',type=float,default=320.);p.add_argument('--fy',type=float,default=320.)
    p.add_argument('--cx',type=float,default=160.);p.add_argument('--cy',type=float,default=160.)
    args=p.parse_args()

    mano=MANO(model_path='/app/dynhamr/models',is_rhand=True,
              num_pca_comps=45,flat_hand_mean=False,batch_size=1,pose2rot=True)

    N=args.samples
    inputs=np.empty((N,63),dtype=np.float32)
    targets=np.empty((N,51),dtype=np.float32)
    noise=0.5

    t0=time.time()
    for i in range(N):
        ts=np.random.randn(3).astype(np.float32)*0.05;ts[2]=np.random.uniform(0.15,0.80)
        rs=np.random.randn(3).astype(np.float32)*0.8
        hs=np.random.randn(45).astype(np.float32)*0.3;hs[:6]*=1.5

        tt=torch.from_numpy(ts.reshape(1,1,3));rt=torch.from_numpy(rs.reshape(1,1,3))
        pt=torch.from_numpy(hs.reshape(1,1,45))
        j3d=run_mano(mano,tt,rt,pt,torch.tensor([[[1.0]]]))['joints'][0,0].cpu().numpy()

        z=np.maximum(j3d[...,2:3],0.01)
        kp=np.column_stack([j3d[...,0]*args.fx/z[...,0]+args.cx,
                            j3d[...,1]*args.fy/z[...,0]+args.cy]).astype(np.float32)
        kp_n=kp+np.random.randn(21,2).astype(np.float32)*noise
        conf=np.full(21,np.random.uniform(0.5,1.0),dtype=np.float32)

        inputs[i]=HandLiftingMLP.pack_input(kp_n[np.newaxis],conf[np.newaxis])[0]
        targets[i]=np.concatenate([ts,rs,hs])

        if (i+1)%1000==0:
            e=time.time()-t0;r=i/e
            print(f"  {i+1}/{N} ({r:.0f} samples/s) ETA {max(N-i,0)/r:.0f}s",flush=True)

    np.savez_compressed(args.output,inputs=inputs,targets=targets)
    e=time.time()-t0
    sz=os.path.getsize(args.output)/1024/1024
    print(f"Done: {N} samples in {e:.0f}s → {args.output} ({sz:.1f}MB)",flush=True)

if __name__=='__main__':
    main()
