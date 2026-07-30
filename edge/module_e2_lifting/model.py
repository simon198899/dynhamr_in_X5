"""Lightweight MLP: 2D keypoints → MANO params (trans + root_orient + hand_pose).

Input:  (B, 63) — 21 kps × 2 (xy) + 21 confidence scores
Output: (B, 51) — trans(3) + root_orient(3) + hand_pose(45)

~160K parameters, ~650KB fp32, inference <0.5ms on CPU.
"""
import numpy as np
import torch
import torch.nn as nn


class HandLiftingMLP(nn.Module):
    """Small MLP that regresses MANO parameters from 2D keypoints."""

    def __init__(self, input_dim=63, hidden_dims=(256, 512, 256), output_dim=51):
        super().__init__()
        layers = []
        prev = input_dim
        for h in hidden_dims:
            layers.extend([
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(inplace=True),
                nn.Dropout(0.05),
            ])
            prev = h
        layers.append(nn.Linear(prev, output_dim))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                nn.init.zeros_(m.bias)

    def forward(self, x):
        """x: (B, 63) flattened keypoints → (B, 51) MANO params."""
        return self.net(x)

    def to_onnx(self, path):
        """Export to ONNX for BPU deployment."""
        dummy = torch.randn(1, 63)
        torch.onnx.export(
            self, dummy, path,
            input_names=['keypoints'],
            output_names=['mano_params'],
            dynamic_axes={'keypoints': {0: 'batch'}, 'mano_params': {0: 'batch'}},
            opset_version=11,
        )
        print(f"ONNX exported to {path}")

    @staticmethod
    def pack_input(keypoints_2d, confidence=None):
        """Convert (N, 21, 2) keypoints + optional conf to flat (N, 63).
        :param keypoints_2d: (N, 21, 2) numpy
        :param confidence: (N, 21) or None → fills 1.0
        :returns (N, 63) numpy
        """
        N = keypoints_2d.shape[0]
        x = keypoints_2d.reshape(N, 42).astype(np.float32)
        if confidence is None:
            c = np.ones((N, 21), dtype=np.float32)
        else:
            c = confidence.reshape(N, 21).astype(np.float32)
        return np.concatenate([x, c], axis=1)

    @staticmethod
    def unpack_output(y, as_numpy=True):
        """Split (N, 51) output into trans(3), root_orient(3), hand_pose(45)."""
        if isinstance(y, torch.Tensor):
            trans = y[:, :3]
            root_orient = y[:, 3:6]
            hand_pose = y[:, 6:51]
            if as_numpy:
                return (trans.detach().cpu().numpy().copy(),
                        root_orient.detach().cpu().numpy().copy(),
                        hand_pose.detach().cpu().numpy().copy())
            return trans, root_orient, hand_pose
        else:
            return y[:, :3], y[:, 3:6], y[:, 6:51]
