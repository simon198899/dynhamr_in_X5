"""Hand model constants shared across all edge modules."""
import numpy as np

MANO_JOINTS = {
    'wrist': 0,
    'index1': 1,
    'index2': 2,
    'index3': 3,
    'middle1': 4,
    'middle2': 5,
    'middle3': 6,
    'pinky1': 7,
    'pinky2': 8,
    'pinky3': 9,
    'ring1': 10,
    'ring2': 11,
    'ring3': 12,
    'thumb1': 13,
    'thumb2': 14,
    'thumb3': 15,
}

OP_IGNORE_JOINTS = None
OP_NUM_JOINTS = 21

# MediaPipe hand landmark indices → our 21-joint ordering
# MediaPipe has 21 landmarks, mapping is direct for most
MEDIAPIPE_TO_MANO = list(range(21))
