"""Compute MANO joint angles from MediaPipe world landmarks (21 × 3D).

MediaPipe world_landmarks are normalized 3D coordinates in a wrist-centered
frame. We compute:
- root_orient: palm plane → axis-angle rotation
- hand_pose: each finger joint angle from parent-child bone vectors
"""
import numpy as np


# MediaPipe landmark index → MANO joint index
MP_IDX = {
    'wrist': 0,
    'thumb_cmc': 1, 'thumb_mcp': 2, 'thumb_ip': 3, 'thumb_tip': 4,
    'index_mcp': 5, 'index_pip': 6, 'index_dip': 7, 'index_tip': 8,
    'middle_mcp': 9, 'middle_pip': 10, 'middle_dip': 11, 'middle_tip': 12,
    'ring_mcp': 13, 'ring_pip': 14, 'ring_dip': 15, 'ring_tip': 16,
    'pinky_mcp': 17, 'pinky_pip': 18, 'pinky_dip': 19, 'pinky_tip': 20,
}

# MANO has 16 joints (1 wrist + 15 finger joints)
# Joint index → parent index in MANO skeleton
MANO_PARENTS = {
    0: -1,      # wrist
    1: 0,       # index1 ← wrist
    2: 1,       # index2 ← index1
    3: 2,       # index3 ← index2
    4: 0,       # middle1 ← wrist
    5: 4,       # middle2 ← middle1
    6: 5,       # middle3 ← middle2
    7: 0,       # pinky1 ← wrist
    8: 7,       # pinky2 ← pinky1
    9: 8,       # pinky3 ← pinky2
    10: 0,      # ring1 ← wrist
    11: 10,     # ring2 ← ring1
    12: 11,     # ring3 ← ring2
    13: 0,      # thumb1 ← wrist
    14: 13,     # thumb2 ← thumb1
    15: 14,     # thumb3 ← thumb2
}

# Mapping from MANO joint index → which MediaPipe landmark provides the bone direction
# bone from parent to child at this joint
MANO_TO_MP_BONE = {
    # Each MANO finger joint has a corresponding MP bone
    1: (0, 5),    # index1: wrist→index_mcp
    2: (5, 6),    # index2: index_mcp→index_pip
    3: (6, 7),    # index3: index_pip→index_dip
    4: (0, 9),    # middle1: wrist→middle_mcp
    5: (9, 10),   # middle2: middle_mcp→middle_pip
    6: (10, 11),  # middle3: middle_pip→middle_dip
    7: (0, 17),   # pinky1: wrist→pinky_mcp
    8: (17, 18),  # pinky2: pinky_mcp→pinky_pip
    9: (18, 19),  # pinky3: pinky_pip→pinky_dip
    10: (0, 13),  # ring1: wrist→ring_mcp
    11: (13, 14), # ring2: ring_mcp→ring_pip
    12: (14, 15), # ring3: ring_pip→ring_dip
    13: (0, 1),   # thumb1: wrist→thumb_cmc
    14: (1, 2),   # thumb2: thumb_cmc→thumb_mcp
    15: (2, 3),   # thumb3: thumb_mcp→thumb_ip
}


def compute_hand_pose_from_mp(world_landmarks):
    """Compute MANO hand_pose (45,) from MediaPipe world_landmarks (21, 3).

    For each MANO finger joint (15 total), compute the axis-angle rotation
    that rotates the rest-pose bone direction to the observed bone direction.

    Returns (45,) axis-angle vector.
    """
    wl = world_landmarks.reshape(21, 3).copy()

    # Center at wrist
    wrist = wl[0]
    wl_centered = wl - wrist

    # Normalize scale: use middle finger MCP distance as reference
    ref_len = np.linalg.norm(wl_centered[9])  # wrist→middle_mcp
    if ref_len < 0.001:
        return np.zeros(45, dtype=np.float32)
    wl_centered /= ref_len

    # MANO rest-pose bone directions (approx, from canonical hand).
    # In MANO canonical frame: hand faces -Z, fingers point +Y, thumb points +X.
    # These are rough approximations of the rest-pose bone vectors.
    rest_bones = {
        # index finger: Y-axis oriented, slightly spread
        1: np.array([0.15, 0.30, -0.05]),
        2: np.array([0.0, 0.25, 0.0]),
        3: np.array([0.0, 0.20, 0.0]),
        # middle finger: straight along Y
        4: np.array([0.0, 0.32, 0.0]),
        5: np.array([0.0, 0.28, 0.0]),
        6: np.array([0.0, 0.22, 0.0]),
        # pinky: Y-axis, significant spread
        7: np.array([-0.15, 0.22, 0.08]),
        8: np.array([0.0, 0.18, 0.0]),
        9: np.array([0.0, 0.15, 0.0]),
        # ring: Y-axis, moderate spread
        10: np.array([-0.08, 0.28, 0.03]),
        11: np.array([0.0, 0.23, 0.0]),
        12: np.array([0.0, 0.18, 0.0]),
        # thumb: X-axis oriented
        13: np.array([0.20, 0.05, 0.10]),
        14: np.array([0.18, 0.02, 0.0]),
        15: np.array([0.15, 0.0, 0.0]),
    }

    angles = []
    for j in range(1, 16):  # MANO joints 1-15 (skip wrist)
        parent_mp, child_mp = MANO_TO_MP_BONE.get(j, (0, 1))
        if parent_mp >= 21 or child_mp >= 21:
            angles.extend([0, 0, 0])
            continue

        # Observed bone direction
        bone_obs = wl_centered[child_mp] - wl_centered[parent_mp]
        bone_len = np.linalg.norm(bone_obs)
        if bone_len < 0.001:
            angles.extend([0, 0, 0])
            continue
        bone_obs /= bone_len

        # Rest bone direction
        bone_rest = rest_bones.get(j, np.array([0, 1, 0]))
        bone_rest = bone_rest / np.linalg.norm(bone_rest)

        # Axis-angle from rest to observed
        axis = np.cross(bone_rest, bone_obs)
        sin_angle = np.linalg.norm(axis)
        cos_angle = np.dot(bone_rest, bone_obs)

        if sin_angle < 1e-6:
            angles.extend([0, 0, 0])
        else:
            axis /= sin_angle
            angle = np.arctan2(sin_angle, cos_angle)
            angles.extend((axis * angle).tolist())

    return np.array(angles, dtype=np.float32)


def compute_root_orient(world_landmarks):
    """Compute root_orient (axis-angle) from palm plane.

    World landmarks are in wrist-centered frame. The palm normal
    defines the hand orientation in canonical camera-aligned frame.
    """
    if world_landmarks is None or world_landmarks.shape[0] < 21:
        return np.zeros(3, dtype=np.float32)

    wl = world_landmarks.reshape(21, 3)

    # Palm plane: wrist + index_mcp(5) + pinky_mcp(17) + middle_mcp(9)
    palm_points = wl[[0, 5, 9, 17]]

    # Plane normal via SVD
    centered = palm_points - palm_points.mean(axis=0)
    U, S, Vt = np.linalg.svd(centered)
    normal = Vt[2]  # smallest singular vector = plane normal

    # Forward direction: wrist → middle finger MCP
    forward = wl[9] - wl[0]
    forward /= max(np.linalg.norm(forward), 1e-6)

    # Right direction: cross(forward, normal)
    right = np.cross(forward, normal)
    right /= max(np.linalg.norm(right), 1e-6)

    # Re-orthogonalize
    up = np.cross(normal, right)

    # Rotation matrix: columns are right, forward, normal
    R = np.column_stack([right, forward, normal])

    # Convert to axis-angle
    theta = np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    if abs(theta) < 1e-6:
        return np.zeros(3, dtype=np.float32)

    lnR = (R - R.T) / max(2.0 * np.sin(theta), 1e-8)
    aa = np.array([lnR[2, 1], lnR[0, 2], lnR[1, 0]], dtype=np.float32)
    return theta * aa


def compute_mano_params(world_landmarks, keypoints_2d, image_w=320, image_h=320,
                        fx=320., fy=320., cx=160., cy=160., real_hand_w=0.10):
    """Complete MANO parameter estimation from MediaPipe output.

    Returns dict with trans(3), root_orient(3), hand_pose(45), depth(float).
    """
    from .depth_estimator import estimate_hand_bbox_2d, depth_from_bbox, estimate_trans

    bbox = estimate_hand_bbox_2d(keypoints_2d)
    depth = depth_from_bbox(bbox, fx, real_hand_w)
    trans = estimate_trans(keypoints_2d[0], depth, fx, fy, cx, cy)
    root_orient = compute_root_orient(world_landmarks)
    hand_pose = compute_hand_pose_from_mp(world_landmarks)

    return {
        'trans': trans,
        'root_orient': root_orient,
        'hand_pose': hand_pose,
        'depth': depth,
    }
