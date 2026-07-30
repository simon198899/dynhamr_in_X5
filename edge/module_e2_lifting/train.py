"""Train HandLiftingMLP on synthetic data from MANO forward model.

No external labels needed — MANO generates (2D keypoints → 3D params) pairs.
Training on X5 CPU takes ~30min for 100K samples × 50 epochs.
"""
import sys, os, time, argparse
import numpy as np
import torch
import torch.nn as nn

_E2_DIR = os.path.dirname(os.path.abspath(__file__))
_EDGE_DIR = os.path.dirname(_E2_DIR)
sys.path.insert(0, _EDGE_DIR)
sys.path.insert(0, _E2_DIR)
from dynhamr_shared import MANO, run_mano
from model import HandLiftingMLP


def generate_batch(mano1, batch_size, fx, fy, cx, cy, noise_std=0.5):
    """Per-sample generation with batch_size=1 MANO to avoid shape issues."""
    B = batch_size
    all_inputs = np.empty((B, 63), dtype=np.float32)
    all_targets = np.empty((B, 51), dtype=np.float32)

    for i in range(B):
        trans_s = np.random.randn(3).astype(np.float32) * 0.05
        trans_s[2] = np.random.uniform(0.15, 0.80)

        root_s = np.random.randn(3).astype(np.float32) * 0.8
        hand_s = np.random.randn(45).astype(np.float32) * 0.3
        hand_s[:6] *= 1.5

        tt = torch.from_numpy(trans_s.reshape(1, 1, 3))
        rt = torch.from_numpy(root_s.reshape(1, 1, 3))
        pt = torch.from_numpy(hand_s.reshape(1, 1, 45))
        rtensor = torch.tensor([[[1.0]]])

        out = run_mano(mano1, tt, rt, pt, rtensor)
        j3d = out['joints'][0, 0].cpu().numpy()

        z = np.maximum(j3d[..., 2:3], 0.01)
        kp_2d = np.column_stack([
            j3d[..., 0] * fx / z[..., 0] + cx,
            j3d[..., 1] * fy / z[..., 0] + cy,
        ]).astype(np.float32)

        kp_noisy = kp_2d + np.random.randn(21, 2).astype(np.float32) * noise_std
        confidence = np.full(21, np.random.uniform(0.5, 1.0), dtype=np.float32)

        all_inputs[i] = HandLiftingMLP.pack_input(kp_noisy[np.newaxis], confidence[np.newaxis])[0]
        all_targets[i] = np.concatenate([trans_s, root_s, hand_s])

    return torch.from_numpy(all_inputs), torch.from_numpy(all_targets)


def compute_loss(pred, target):
    """Weighted loss: MSE trans + MSE root_orient + MSE hand_pose."""
    t_pred = pred[:, :3];    t_targ = target[:, :3]
    r_pred = pred[:, 3:6];   r_targ = target[:, 3:6]
    h_pred = pred[:, 6:51];  h_targ = target[:, 6:51]

    L_trans  = nn.functional.mse_loss(t_pred, t_targ)
    L_root   = nn.functional.mse_loss(r_pred, r_targ)
    L_hand   = nn.functional.mse_loss(h_pred, h_targ)

    # trans/root units are meters/radians, hand_pose is ∼0.3 range
    # Normalize: 1m trans error ≈ 100px, 1rad rot ≈ 60 deg, 1.0 hand ≈ extreme
    return 10.0 * L_trans + 5.0 * L_root + 1.0 * L_hand, {
        'trans': L_trans.item(), 'root': L_root.item(), 'hand': L_hand.item()
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--steps-per-epoch', type=int, default=200)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--mano-path', default='/app/dynhamr/models')
    parser.add_argument('--output', default='/app/dynhamr/module_e2_lifting/models/e2_lifting.pth')
    parser.add_argument('--fx', type=float, default=320.)
    parser.add_argument('--fy', type=float, default=320.)
    parser.add_argument('--cx', type=float, default=160.)
    parser.add_argument('--cy', type=float, default=160.)
    args = parser.parse_args()

    device = torch.device('cpu')
    print(f"Device: {device}")

    # Load MANO with batch_size=1 for per-sample data generation
    print("Loading MANO (batch_size=1 for data gen)...")
    mano1 = MANO(model_path=args.mano_path, is_rhand=True,
                 num_pca_comps=45, flat_hand_mean=False,
                 batch_size=1, pose2rot=True)
    print("MANO loaded.")

    # Model
    model = HandLiftingMLP().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")

    # Training
    total_steps = args.epochs * args.steps_per_epoch
    best_loss = float('inf')
    t0 = time.time()
    step = 0

    for epoch in range(args.epochs):
        epoch_losses = []
        for _ in range(args.steps_per_epoch):
            inputs, targets = generate_batch(
                mano1, args.batch, args.fx, args.fy, args.cx, args.cy)
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            pred = model(inputs)
            loss, loss_dict = compute_loss(pred, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_losses.append(loss.item())
            step += 1

        scheduler.step()
        avg_loss = np.mean(epoch_losses)

        # Eval on one batch without noise
        model.eval()
        with torch.no_grad():
            inputs_clean, targets_clean = generate_batch(
                mano1, args.batch, args.fx, args.fy, args.cx, args.cy, noise_std=0.0)
            pred_clean = model(inputs_clean)
            val_loss, val_dict = compute_loss(pred_clean, targets_clean)
        model.train()

        elapsed = time.time() - t0
        print(f"Epoch {epoch+1:3d}/{args.epochs}  "
              f"train={avg_loss:.4f}  val={val_loss:.4f}  "
              f"T={val_dict['trans']:.4f} R={val_dict['root']:.4f} H={val_dict['hand']:.4f}  "
              f"lr={scheduler.get_last_lr()[0]:.2e}  [{elapsed:.0f}s]",
              flush=True)

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save({
                'model': model.state_dict(),
                'args': vars(args),
                'val_loss': val_loss,
            }, args.output)
            print(f"  → Saved best model ({val_loss:.4f})", flush=True)

    elapsed = time.time() - t0
    print(f"\nTraining complete: {elapsed:.0f}s, best val_loss={best_loss:.4f}")
    print(f"Model saved to: {args.output}")

    # Export to ONNX
    model.eval()
    onnx_path = args.output.replace('.pth', '.onnx')
    model.to_onnx(onnx_path)
    print(f"ONNX exported to: {onnx_path}")


if __name__ == '__main__':
    main()
