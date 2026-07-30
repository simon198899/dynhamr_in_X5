"""3D hand pose estimation from 2D keypoints + MediaPipe world landmarks.

Estimates:
  - trans (3,): wrist 3D position in camera frame (meters)
  - root_orient (3,): global hand orientation in axis-angle
  - hand_pose (45,): finger articulation (axis-angle), initialized from mean
"""
import numpy as np
import cv2


def estimate_hand_bbox_2d(keypoints_2d):
    """Compute bounding box (x1,y1,x2,y2) from 21 2D keypoints.
    :param keypoints_2d: (21, 2) or (N, 21, 2)
    :returns (x1, y1, x2, y2)
    """
    if keypoints_2d.ndim == 3:
        kp = keypoints_2d.reshape(-1, 2)
    else:
        kp = keypoints_2d
    valid = (kp[:, 0] > 0) | (kp[:, 1] > 0)
    if not valid.any():
        return 0, 0, 1, 1
    kp_v = kp[valid]
    return float(kp_v[:, 0].min()), float(kp_v[:, 1].min()), \
           float(kp_v[:, 0].max()), float(kp_v[:, 1].max())


def depth_from_bbox(bbox_2d, fx, real_hand_w=0.10):
    """Estimate depth from 2D bbox width.
    :param bbox_2d: (x1, y1, x2, y2)
    :param fx: camera focal length in pixels
    :param real_hand_w: real hand width in meters (~10cm)
    :returns depth in meters
    """
    x1, y1, x2, y2 = bbox_2d
    w = max(x2 - x1, 1.0)  # bbox width in pixels
    z = fx * real_hand_w / w
    return max(0.05, min(z, 2.0))  # clamp to [5cm, 2m]


def estimate_trans(wrist_2d, depth, fx, fy, cx, cy):
    """Estimate 3D wrist position from 2D wrist + depth.
    :param wrist_2d: (2,) wrist pixel coordinates
    :param depth: estimated depth in meters
    :returns trans (3,) in meters, camera frame
    """
    wx, wy = wrist_2d
    tx = (wx - cx) * depth / fx
    ty = (wy - cy) * depth / fy
    tz = depth
    return np.array([tx, ty, tz], dtype=np.float32)


def estimate_root_orient_from_palm(world_landmarks):
    """Estimate root_orient (axis-angle) from palm plane in world landmarks.

    MediaPipe world landmarks are normalized 3D in wrist-centered frame.
    The palm plane is defined by wrist(0) + MCP joints(5,9,13,17).
    We align the canonical MANO hand (palm facing -Z, fingers along +Y)
    to this orientation.

    :param world_landmarks: (21, 3) normalized world landmarks
    :returns root_orient (3,) axis-angle, or None if unreliable
    """
    if world_landmarks is None or world_landmarks.shape[0] < 21:
        return None

    wl = world_landmarks.reshape(21, 3)

    # Build palm coordinate frame from landmarks
    # MCP joints: index(5), middle(9), ring(13), pinky(17)
    wrist = wl[0]
    index_mcp = wl[5]
    middle_mcp = wl[9]
    pinky_mcp = wl[17]

    # Palm normal: cross product of (index→pinky) × (wrist→middle)
    across = pinky_mcp - index_mcp
    forward = middle_mcp - wrist
    normal = np.cross(across, forward)
    normal = normal / (np.linalg.norm(normal) + 1e-8)

    # Y axis: wrist → middle finger MCP (forward direction of hand)
    y_axis = forward / (np.linalg.norm(forward) + 1e-8)

    # Z axis: palm normal (points outward from palm)
    z_axis = normal

    # X axis: cross(Y, Z) — right direction
    x_axis = np.cross(y_axis, z_axis)
    x_axis = x_axis / (np.linalg.norm(x_axis) + 1e-8)

    # Re-orthogonalize Y
    y_axis = np.cross(z_axis, x_axis)

    # Rotation matrix: columns are x, y, z
    R = np.column_stack([x_axis, y_axis, z_axis])

    # Convert to axis-angle
    return rotation_matrix_to_aa_np(R)


def rotation_matrix_to_aa_np(R):
    """Convert 3×3 rotation matrix to axis-angle (3,) using numpy."""
    theta = np.arccos((np.trace(R) - 1.0) / 2.0)
    if abs(theta) < 1e-6:
        return np.zeros(3, dtype=np.float32)
    # Skew-symmetric part
    lnR = (R - R.T) / (2.0 * np.sin(theta))
    w = np.array([lnR[2, 1], lnR[0, 2], lnR[1, 0]], dtype=np.float32)
    return theta * w


def estimate_hand_pose_from_world(world_landmarks):
    """Estimate MANO hand_pose (45,) from MediaPipe world landmarks.

    Maps normalized 3D joint positions to MANO joint angles.
    Currently returns mean pose — full IK is complex and will be added
    when Module E2 (lightweight HaMeR) is ready.

    :param world_landmarks: (21, 3) normalized joint positions
    :returns hand_pose (45,) axis-angle, zero = mean pose
    """
    # For now, return mean pose (all zeros).
    # Module E2 will replace this with proper 2D→3D→MANO lifting.
    return np.zeros(45, dtype=np.float32)
