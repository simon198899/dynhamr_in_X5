"""E2 accuracy test: compare predicted MANO params and 3D joints against ground truth.

Metrics:
  - Trans error (mm)       — wrist position in 3D
  - Root orient error (deg) — hand rotation
  - Hand pose error (rad)   — finger joint angles (45-dim PCA)
  - Joints3D error (mm)    — final 3D joint positions (MANO forward)
  - Reprojection error (px) — 2D keypoint reprojection
  - Latency (ms) per sample

Tests both PyTorch and ONNX backends.
"""
import sys, os, time, argparse
import numpy as np

_E2_DIR = os.path.dirname(os.path.abspath(__file__))
_EDGE_DIR = os.path.dirname(_E2_DIR)
sys.path.insert(0, _EDGE_DIR)
sys.path.insert(0, _E2_DIR)

from dynhamr_shared import MANO, run_mano
from model import HandLiftingMLP
import torch


def generate_test_set(mano, N, fx, fy, cx, cy, noise_std=0.5, seed=42):
    """Generate N test samples with ground truth MANO params.

    Returns dict:
      inputs:      (N, 63)  noisy 2D keypoints + confidence
      targets:     (N, 51)  GT trans(3) + root_orient(3) + hand_pose(45)
      joints3d_gt: (N, 21, 3) GT 3D joints
      kps_clean:   (N, 21, 2) noise-free 2D keypoints
    """
    np.random.seed(seed)
    inputs = np.empty((N, 63), dtype=np.float32)
    targets = np.empty((N, 51), dtype=np.float32)
    joints3d_gt = np.empty((N, 21, 3), dtype=np.float32)
    kps_clean = np.empty((N, 21, 2), dtype=np.float32)

    for i in range(N):
        # Random MANO params
        trans = np.random.randn(3).astype(np.float32) * 0.05
        trans[2] = np.random.uniform(0.15, 0.80)  # depth 15cm-80cm

        root_orient = np.random.randn(3).astype(np.float32) * 0.8
        hand_pose = np.random.randn(45).astype(np.float32) * 0.3
        hand_pose[:6] *= 1.5  # wrist/fingers have higher variance

        # MANO forward
        tt = torch.from_numpy(trans.reshape(1, 1, 3))
        rt = torch.from_numpy(root_orient.reshape(1, 1, 3))
        pt = torch.from_numpy(hand_pose.reshape(1, 1, 45))
        rtensor = torch.tensor([[[1.0]]])

        out = run_mano(mano, tt, rt, pt, rtensor)
        j3d = out['joints'][0, 0].cpu().numpy()  # (21, 3)

        # Project to 2D
        z = np.maximum(j3d[..., 2:3], 0.01)
        kp = np.column_stack([
            j3d[..., 0] * fx / z[..., 0] + cx,
            j3d[..., 1] * fy / z[..., 0] + cy,
        ]).astype(np.float32)

        kp_noisy = kp + np.random.randn(21, 2).astype(np.float32) * noise_std
        confidence = np.full(21, np.random.uniform(0.5, 1.0), dtype=np.float32)

        inputs[i] = HandLiftingMLP.pack_input(kp_noisy[np.newaxis], confidence[np.newaxis])[0]
        targets[i] = np.concatenate([trans, root_orient, hand_pose])
        joints3d_gt[i] = j3d
        kps_clean[i] = kp

        if (i + 1) % 200 == 0:
            print(f"  generating {i+1}/{N}...", flush=True)

    return {
        'inputs': inputs,
        'targets': targets,
        'joints3d_gt': joints3d_gt,
        'kps_clean': kps_clean,
    }


def compute_metrics(pred, targets, joints3d_gt, mano_pred, fx, fy, cx, cy):
    """Compute all accuracy metrics.

    pred:         (N, 51) predicted MANO params
    targets:      (N, 51) ground truth params
    joints3d_gt:  (N, 21, 3) GT joints
    mano_pred:    (N, 21, 3) MANO-forwarded joints from prediction
    """
    trans_pred = pred[:, :3]
    trans_gt = targets[:, :3]
    root_pred = pred[:, 3:6]
    root_gt = targets[:, 3:6]
    hand_pred = pred[:, 6:51]
    hand_gt = targets[:, 6:51]

    # 1. Translation error (mm)
    trans_err = np.linalg.norm(trans_pred - trans_gt, axis=1) * 1000  # m→mm

    # 2. Root orientation error (degrees) — angular distance
    # Using Frobenius norm of rotation matrix difference
    from scipy.spatial.transform import Rotation as R
    root_err_deg = []
    for i in range(len(root_pred)):
        rp = R.from_rotvec(root_pred[i])
        rg = R.from_rotvec(root_gt[i])
        # angle between two rotations
        d = (rp.inv() * rg).magnitude()
        root_err_deg.append(np.degrees(d))
    root_err_deg = np.array(root_err_deg)

    # 3. Hand pose error (radians, per-dimension)
    hand_err = np.linalg.norm(hand_pred - hand_gt, axis=1)

    # 4. 3D joint error (mm)
    joints_err = np.linalg.norm(mano_pred - joints3d_gt, axis=2).mean(axis=1) * 1000

    # 5. Reprojection error (px)
    z = np.maximum(mano_pred[..., 2:3], 0.01)
    kp_pred = np.concatenate([
        mano_pred[..., 0:1] * fx / z + cx,
        mano_pred[..., 1:2] * fy / z + cy,
    ], axis=2)
    z_gt = np.maximum(joints3d_gt[..., 2:3], 0.01)
    kp_gt = np.concatenate([
        joints3d_gt[..., 0:1] * fx / z_gt + cx,
        joints3d_gt[..., 1:2] * fy / z_gt + cy,
    ], axis=2)
    reproj_err = np.linalg.norm(kp_pred - kp_gt, axis=2).mean(axis=1)

    return {
        'trans_mm':       trans_err,
        'root_deg':       root_err_deg,
        'hand_pose_rad':  hand_err,
        'joints3d_mm':    joints_err,
        'reproj_px':      reproj_err,
    }


def print_stats(name, arr, unit=''):
    """Print statistics for a metric array."""
    if len(arr) == 0:
        print(f"  {name:20s}: NO DATA")
        return
    mean = np.mean(arr)
    std = np.std(arr)
    p50 = np.percentile(arr, 50)
    p95 = np.percentile(arr, 95)
    p99 = np.percentile(arr, 99)
    print(f"  {name:20s}: mean={mean:7.2f}{unit}  std={std:7.2f}  p50={p50:7.2f}  p95={p95:7.2f}  p99={p99:7.2f}")


def main():
    parser = argparse.ArgumentParser(description='E2 Accuracy Test')
    parser.add_argument('--model', default='/app/dynhamr/module_e2_lifting/models/e2_lifting.pth',
                        help='Path to trained model (.pth or .onnx)')
    parser.add_argument('--backend', default='torch', choices=['torch', 'onnx'],
                        help='Inference backend')
    parser.add_argument('--mano-path', default='/app/dynhamr/models')
    parser.add_argument('--samples', type=int, default=500,
                        help='Number of test samples (more = better stats)')
    parser.add_argument('--noise', type=float, default=0.5,
                        help='2D keypoint noise std (px)')
    parser.add_argument('--fx', type=float, default=320.)
    parser.add_argument('--fy', type=float, default=320.)
    parser.add_argument('--cx', type=float, default=160.)
    parser.add_argument('--cy', type=float, default=160.)
    parser.add_argument('--warmup', type=int, default=50,
                        help='Warmup inference calls')
    args = parser.parse_args()

    print("=" * 60)
    print("E2 Accuracy Test")
    print("=" * 60)
    print(f"  Model:   {args.model}")
    print(f"  Backend: {args.backend}")
    print(f"  Samples: {args.samples}")
    print(f"  Noise:   {args.noise} px")
    print(f"  Camera:  {args.fx}x{args.fy} @ ({args.cx},{args.cy})")

    # ── Step 1: Load MANO for ground truth generation ──
    print("\n[1/4] Loading MANO...")
    mano = MANO(model_path=args.mano_path, is_rhand=True,
                num_pca_comps=45, flat_hand_mean=False,
                batch_size=1, pose2rot=True)

    # ── Step 2: Generate test set ──
    print(f"\n[2/4] Generating {args.samples} test samples (noise={args.noise}px)...")
    t0 = time.time()
    data = generate_test_set(mano, args.samples,
                             args.fx, args.fy, args.cx, args.cy,
                             noise_std=args.noise)
    gen_time = time.time() - t0
    print(f"  Done in {gen_time:.1f}s ({args.samples/gen_time:.0f} samples/s)")

    # ── Step 3: Load model and run inference ──
    print(f"\n[3/4] Loading E2 model ({args.backend})...")
    if args.backend == 'torch':
        model = HandLiftingMLP()
        ckpt = torch.load(args.model, map_location='cpu')
        model.load_state_dict(ckpt['model'])
        model.eval()
        print(f"  Loaded from {args.model} (val_loss={ckpt.get('val_loss', '?'):.4f})")

        # Warmup
        print(f"  Warming up ({args.warmup} calls)...")
        for _ in range(args.warmup):
            x = torch.from_numpy(data['inputs'][:1])
            _ = model(x)

        # Batch inference
        print(f"  Running inference on {args.samples} samples...")
        t0 = time.time()
        with torch.no_grad():
            x_batch = torch.from_numpy(data['inputs'])
            y = model(x_batch).numpy()
        infer_time = time.time() - t0

    elif args.backend == 'onnx':
        import onnxruntime as ort
        session = ort.InferenceSession(args.model, providers=['CPUExecutionProvider'])
        print(f"  Loaded from {args.model}")

        # Warmup
        print(f"  Warming up ({args.warmup} calls)...")
        for _ in range(args.warmup):
            _ = session.run(['mano_params'], {'keypoints': data['inputs'][:1].astype(np.float32)})

        # Batch inference
        print(f"  Running inference on {args.samples} samples...")
        t0 = time.time()
        y = session.run(['mano_params'], {'keypoints': data['inputs'].astype(np.float32)})[0]
        infer_time = time.time() - t0

    ms_per_sample = infer_time / args.samples * 1000
    print(f"  Done in {infer_time:.3f}s ({ms_per_sample:.2f} ms/sample)")

    trans_pred, root_pred, hand_pred = HandLiftingMLP.unpack_output(y, as_numpy=True)
    pred_all = np.concatenate([trans_pred, root_pred, hand_pred], axis=1)

    # ── Step 4: Forward through MANO to get 3D joints ──
    print(f"\n[4/4] Computing MANO forward for 3D joints (per-sample due to run_mano batch limit)...")
    # run_mano's is_right broadcasting only works with B=1, so loop with batch_size=1 MANO
    mano_joints = np.empty((args.samples, 21, 3), dtype=np.float32)
    t0 = time.time()
    for i in range(args.samples):
        tt = torch.from_numpy(trans_pred[i].reshape(1, 1, 3))
        rt = torch.from_numpy(root_pred[i].reshape(1, 1, 3))
        pt = torch.from_numpy(hand_pred[i].reshape(1, 1, 45))
        rtensor = torch.tensor([[[1.0]]])
        out = run_mano(mano, tt, rt, pt, rtensor)
        mano_joints[i] = out['joints'][0, 0].cpu().numpy()
        if (i + 1) % 100 == 0:
            print(f"  MANO forward {i+1}/{args.samples} ({100*(i+1)/args.samples:.0f}%)", flush=True)
    mano_time = time.time() - t0
    print(f"  Done in {mano_time:.1f}s ({args.samples/mano_time:.0f} samples/s)")

    # ── Compute metrics ──
    metrics = compute_metrics(pred_all, data['targets'], data['joints3d_gt'],
                              mano_joints, args.fx, args.fy, args.cx, args.cy)

    # ── Print results ──
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print_stats("Trans error",     metrics['trans_mm'],      'mm')
    print_stats("Root orient err", metrics['root_deg'],      'deg')
    print_stats("Hand pose norm",  metrics['hand_pose_rad'], 'rad')
    print_stats("Joints3D error",  metrics['joints3d_mm'],   'mm')
    print_stats("Reproj error",    metrics['reproj_px'],     'px')
    print(f"\n  Inference latency:   {ms_per_sample:.2f} ms/sample")
    print(f"  Throughput:           {args.samples/infer_time:.0f} samples/s")

    # ── Quality summary ──
    j3d_mean = np.mean(metrics['joints3d_mm'])
    reproj_mean = np.mean(metrics['reproj_px'])
    print("\n" + "-" * 40)
    print("QUALITY SUMMARY")
    print("-" * 40)
    if reproj_mean < 5:
        print(f"  [PASS] Reprojection error {reproj_mean:.1f}px — well below MediaPipe noise floor (~5px)")
    elif reproj_mean < 10:
        print(f"  [WARN] Reprojection error {reproj_mean:.1f}px — usable, some error visible")
    else:
        print(f"  [FAIL] Reprojection error {reproj_mean:.1f}px — too large, check model")

    if j3d_mean < 10:
        print(f"  [PASS] 3D joint error {j3d_mean:.1f}mm — sub-cm accuracy")
    elif j3d_mean < 20:
        print(f"  [WARN] 3D joint error {j3d_mean:.1f}mm — ~1-2cm, OK for coarse tracking")
    else:
        print(f"  [FAIL] 3D joint error {j3d_mean:.1f}mm — too large for tracking")

    return metrics


if __name__ == '__main__':
    main()
