"""MANO hand model wrapper (CPU-only, uses smplx)."""
import torch
import torch.nn as nn
import numpy as np
import pickle
from typing import Optional

# Use smplx from pip package
from smplx.body_models import MANO as MANOLayer
from smplx.lbs import vertices2joints
from smplx.utils import MANOOutput, to_tensor
from smplx.vertex_ids import vertex_ids


class MANO(MANOLayer):
    """Extended MANO model with 21 keypoint joints.

    Adds extra joints via vertex_ids and joint_map to get
    OpenPose-compatible 21-joint output from the standard MANO 16 joints.
    """
    def __init__(self, *args, joint_regressor_extra: Optional[str] = None,
                 pose2rot: bool = True, **kwargs):
        super(MANO, self).__init__(*args, **kwargs)

        # Map from MANO internal to OpenPose 21-joint ordering
        mano_to_openpose = [0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6,
                            18, 10, 11, 12, 19, 7, 8, 9, 20]

        if joint_regressor_extra is not None:
            self.register_buffer(
                'joint_regressor_extra',
                torch.tensor(
                    pickle.load(open(joint_regressor_extra, 'rb'),
                                encoding='latin1'), dtype=torch.float32))

        self.register_buffer(
            'extra_joints_idxs',
            to_tensor(list(vertex_ids['mano'].values()), dtype=torch.long))
        self.register_buffer(
            'joint_map',
            torch.tensor(mano_to_openpose, dtype=torch.long))
        self.pose2rot = pose2rot

    def forward(self, *args, **kwargs) -> MANOOutput:
        mano_output = super(MANO, self).forward(*args, **kwargs)
        extra_joints = torch.index_select(
            mano_output.vertices, 1, self.extra_joints_idxs)
        joints = torch.cat([mano_output.joints, extra_joints], dim=1)
        joints = joints[:, self.joint_map, :]
        if hasattr(self, 'joint_regressor_extra'):
            extra_joints = vertices2joints(
                self.joint_regressor_extra, mano_output.vertices)
            joints = torch.cat([joints, extra_joints], dim=1)
        mano_output.joints = joints
        return mano_output


def load_mano_model(model_path, batch_size=1, **kwargs):
    """Load MANO model from pickle file.
    :param model_path: path to MANO_RIGHT.pkl or directory containing it
    :param batch_size: batch size for the model buffer
    :returns MANO model instance
    """
    mano_cfg = dict(
        model_path=model_path,
        is_rhand=True,
        num_pca_comps=45,
        flat_hand_mean=False,
        batch_size=batch_size,
        pose2rot=True,
        **kwargs
    )
    return MANO(**mano_cfg)
