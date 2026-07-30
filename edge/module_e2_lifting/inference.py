"""E2 inference wrapper — supports both PyTorch and ONNX backends.

Usage:
    # PyTorch (training, debug)
    predictor = E2Predictor('models/e2_lifting.pth', backend='torch')

    # ONNX (deployment, BPU-compatible)
    predictor = E2Predictor('models/e2_lifting.onnx', backend='onnx')

    # Predict from E1 keypoints
    result = predictor.predict(kps_2d, kps_conf)
    # result: {'trans': (3,), 'root_orient': (3,), 'hand_pose': (45,)}
"""
import numpy as np
from .model import HandLiftingMLP


class E2Predictor:
    """E2 hand lifting predictor. Takes 2D keypoints, returns MANO params."""

    def __init__(self, model_path, backend='torch'):
        self.backend = backend
        self.model_path = model_path

        if backend == 'torch':
            import torch
            self.model = HandLiftingMLP()
            ckpt = torch.load(model_path, map_location='cpu')
            self.model.load_state_dict(ckpt['model'])
            self.model.eval()
            self._torch = torch
        elif backend == 'onnx':
            import onnxruntime as ort
            self._ort = ort
            self._session = ort.InferenceSession(
                model_path, providers=['CPUExecutionProvider'])
        else:
            raise ValueError(f"Unknown backend: {backend}")

    def predict(self, keypoints_2d, confidence=None):
        """Predict MANO params from 2D keypoints.

        :param keypoints_2d: (21, 2) or (N, 21, 2) numpy array
        :param confidence: (21,) or (N, 21) optional
        :returns dict with trans, root_orient, hand_pose
        """
        single = (keypoints_2d.ndim == 2)
        if single:
            keypoints_2d = keypoints_2d[np.newaxis, ...]
            if confidence is not None and confidence.ndim == 1:
                confidence = confidence[np.newaxis, ...]

        x = HandLiftingMLP.pack_input(keypoints_2d, confidence).astype(np.float32)

        if self.backend == 'torch':
            with self._torch.no_grad():
                y = self.model(self._torch.from_numpy(x))
            y = y.numpy()
        else:  # onnx
            y = self._session.run(['mano_params'], {'keypoints': x})[0]

        trans, root_orient, hand_pose = HandLiftingMLP.unpack_output(y, as_numpy=True)

        if single:
            trans = trans[0]; root_orient = root_orient[0]; hand_pose = hand_pose[0]

        return {
            'trans': trans,
            'root_orient': root_orient,
            'hand_pose': hand_pose,
        }

    def __call__(self, *args, **kwargs):
        return self.predict(*args, **kwargs)
