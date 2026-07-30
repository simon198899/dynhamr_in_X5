"""Fast training from pre-generated numpy data — no MANO overhead per epoch."""
import sys,os,time,argparse
import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from model import HandLiftingMLP

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default='/app/dynhamr/module_e2_lifting/models/train_data.npz')
    p.add_argument('--epochs',type=int,default=50)
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--lr',type=float,default=1e-3)
    p.add_argument('--output',default='/app/dynhamr/module_e2_lifting/models/e2_lifting.pth')
    args=p.parse_args()

    print(f"Loading {args.data}...")
    d=np.load(args.data)
    X,y=d['inputs'],d['targets']
    N=X.shape[0]
    print(f"  {N} samples, {X.shape[1]}→{y.shape[1]}")

    # Split train/val
    np.random.seed(42);perm=np.random.permutation(N)
    split=int(N*0.8)
    X_train,y_train=X[perm[:split]],y[perm[:split]]
    X_val,y_val=X[perm[split:]],y[perm[split:]]
    print(f"  train={len(X_train)} val={len(X_val)}")

    model=HandLiftingMLP()
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.epochs)
    print(f"  Params: {sum(p.numel() for p in model.parameters()):,}")

    def loss_fn(pred,targ):
        L_t=nn.functional.mse_loss(pred[:,:3],targ[:,:3])
        L_r=nn.functional.mse_loss(pred[:,3:6],targ[:,3:6])
        L_h=nn.functional.mse_loss(pred[:,6:51],targ[:,6:51])
        return 10*L_t+5*L_r+1*L_h

    best_loss=float('inf');t0=time.time()
    steps_per_epoch=len(X_train)//args.batch

    for ep in range(args.epochs):
        # Shuffle
        p=np.random.permutation(len(X_train));X_train=X_train[p];y_train=y_train[p]
        losses=[]
        for i in range(0,len(X_train),args.batch):
            xb=torch.from_numpy(X_train[i:i+args.batch])
            yb=torch.from_numpy(y_train[i:i+args.batch])
            opt.zero_grad()
            loss=loss_fn(model(xb),yb);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step();losses.append(loss.item())
        sched.step()

        # Val
        model.eval()
        with torch.no_grad():
            vl=loss_fn(model(torch.from_numpy(X_val)),torch.from_numpy(y_val)).item()
        model.train()

        avg=np.mean(losses)
        if vl<best_loss:
            best_loss=vl
            torch.save({'model':model.state_dict(),'val_loss':vl},args.output)
            print(f"  * save ({vl:.4f})",flush=True,end='')

        e=time.time()-t0
        print(f"\rEpoch {ep+1:3d}/{args.epochs} train={avg:.4f} val={vl:.4f} best={best_loss:.4f} [{e:.0f}s]",
              flush=True)

    # Export ONNX
    model.eval()
    model.to_onnx(args.output.replace('.pth','.onnx'))
    print(f"\nDone: best={best_loss:.4f} in {time.time()-t0:.0f}s")
    print(f"Model: {args.output}")
    print(f"ONNX:  {args.output.replace('.pth','.onnx')}")

if __name__=='__main__':
    main()
