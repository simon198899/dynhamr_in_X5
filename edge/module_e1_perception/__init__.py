"""Module E1: 2D Hand Perception.

Captures frames from MIPI camera and extracts 21 2D hand keypoints per hand
using MediaPipe Hands, ready for downstream 3D lifting (Module E2).

Pipeline: Camera → MediaPipe Hands → 2D Keypoints + Handedness
"""

from .camera_capture import CameraCapture, Frame
from .keypoint_2d import HandKeypointExtractor, Hand2DResult
from .e1_pipeline import E1Pipeline
