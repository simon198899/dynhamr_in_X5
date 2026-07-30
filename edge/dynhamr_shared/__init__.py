"""DynHaMR edge shared library — extracted from original Dyn-HaMR codebase.

Provides:
    - MANO hand model wrapper
    - Rotation conversions (axis-angle ↔ matrix ↔ quaternion)
    - Camera projection utilities
    - BMC biomechanical constraint loss
    - Core optimization loss functions
    - MANO forward pass helper
"""

# Monkey-patch numpy for chumpy compatibility (MANO models use chumpy serialization)
import numpy as _np
_np.bool = _np.bool_
_np.int = _np.int_
_np.float = _np.float64
_np.complex = _np.complex128
_np.object = _np.object_
_np.unicode = _np.str_
_np.str = _np.str_
_np.nan = _np.nan
_np.inf = _np.inf

from .specs import MANO_JOINTS, OP_IGNORE_JOINTS, OP_NUM_JOINTS
from .mano_wrapper import MANO, load_mano_model
from .rotation import (
    batch_rodrigues,
    rotation_matrix_to_angle_axis,
    angle_axis_to_rotation_matrix,
    angle_axis_to_quaternion,
    quaternion_to_rotation_matrix,
)
from .camera import (
    reproject,
    invert_camera,
    perspective_projection,
    compose_cameras,
)
from .bio_loss import BMCLoss
from .utils import run_mano, detach_all, move_to

__all__ = [
    "MANO", "load_mano_model",
    "MANO_JOINTS", "OP_IGNORE_JOINTS", "OP_NUM_JOINTS",
    "batch_rodrigues", "rotation_matrix_to_angle_axis",
    "angle_axis_to_rotation_matrix", "angle_axis_to_quaternion",
    "quaternion_to_rotation_matrix",
    "reproject", "invert_camera", "perspective_projection",
    "compose_cameras",
    "BMCLoss",
    "run_mano", "detach_all", "move_to",
]
