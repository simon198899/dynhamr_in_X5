"""2D hand keypoint extraction via MediaPipe Hands.

Extracts 21 2D hand landmarks per detected hand, along with handedness
(left/right) and confidence scores.
"""
import time
import numpy as np
import cv2
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision


# MediaPipe hand landmark names → MANO joint names mapping
# Both use 21 points in the same wrist→fingers order
MP_LANDMARK_NAMES = [
    'wrist',                    # 0
    'thumb_cmc', 'thumb_mcp', 'thumb_ip', 'thumb_tip',    # 1-4
    'index_mcp', 'index_pip', 'index_dip', 'index_tip',   # 5-8
    'middle_mcp', 'middle_pip', 'middle_dip', 'middle_tip',  # 9-12
    'ring_mcp', 'ring_pip', 'ring_dip', 'ring_tip',       # 13-16
    'pinky_mcp', 'pinky_pip', 'pinky_dip', 'pinky_tip',   # 17-20
]

# Direct mapping: MediaPipe 21 landmarks ↔ MANO 21 joints
# Both follow the standard OpenPose hand ordering
MP_TO_MANO_IDX = list(range(21))


@dataclass
class Hand2DResult:
    """2D keypoint detection result for one frame."""
    handedness: List[str]           # e.g. ['Right', 'Left']
    handedness_conf: List[float]    # confidence per hand
    keypoints: np.ndarray           # (N_hands, 21, 2) pixel coordinates
    keypoints_conf: np.ndarray      # (N_hands, 21) confidence per landmark
    world_landmarks: Optional[np.ndarray] = None  # (N_hands, 21, 3) if available
    elapsed_ms: float = 0.0


class HandTrackerSimple:
    """Simple optical-flow-based tracker between MediaPipe detections.

    Uses sparse optical flow (LK) to track keypoints between frames,
    reducing the need to run heavy detection on every frame.
    """

    def __init__(self):
        self._prev_gray = None
        self._prev_kps = None   # (N_hands, 21, 2)
        self._prev_hands = None  # Hand2DResult

    def update(self, bgr: np.ndarray, mp_result: Hand2DResult):
        """Feed a new MediaPipe detection result."""
        self._prev_gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        self._prev_kps = mp_result.keypoints.copy() if mp_result.keypoints.shape[0] > 0 else None
        self._prev_hands = mp_result

    def track(self, bgr: np.ndarray) -> Hand2DResult:
        """Track keypoints from previous frame using optical flow.
        Returns estimated keypoints for the current frame.
        """
        if self._prev_kps is None or self._prev_hands is None:
            return Hand2DResult(
                handedness=[], handedness_conf=[],
                keypoints=np.zeros((0, 21, 2), dtype=np.float32),
                keypoints_conf=np.zeros((0, 21), dtype=np.float32),
                elapsed_ms=0.0,
            )

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        n_hands = self._prev_kps.shape[0]
        tracked = np.zeros_like(self._prev_kps)

        for h in range(n_hands):
            prev_pts = self._prev_kps[h].reshape(-1, 1, 2).astype(np.float32)
            next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
                self._prev_gray, gray, prev_pts, None,
                winSize=(15, 15), maxLevel=2,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
            )
            tracked[h] = next_pts.reshape(21, 2)

        self._prev_gray = gray
        self._prev_kps = tracked

        return Hand2DResult(
            handedness=list(self._prev_hands.handedness),
            handedness_conf=list(self._prev_hands.handedness_conf),
            keypoints=tracked,
            keypoints_conf=self._prev_hands.keypoints_conf,
            elapsed_ms=0.0,
        )


@dataclass
class E1Output:
    """Standardized output from Module E1 to Module E2."""
    frame_id: int
    timestamp: float
    bgr: np.ndarray                         # original frame (H, W, 3)
    hand_results: Hand2DResult
    # Camera intrinsics (placeholder — will be calibrated per setup)
    fx: float = 500.0
    fy: float = 500.0
    cx: float = 320.0
    cy: float = 320.0


class HandKeypointExtractor:
    """Extract 21 2D hand keypoints using MediaPipe Hands.

    Uses the MediaPipe Vision API (mediapipe.tasks) for the most
    efficient inference path.

    Usage:
        extractor = HandKeypointExtractor(max_num_hands=2, min_confidence=0.5)
        result = extractor.detect(bgr_frame)
        print(result.keypoints.shape)  # (2, 21, 2)
    """

    def __init__(self, max_num_hands: int = 2,
                 min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5):
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self._hands: Optional[mp.solutions.hands.Hands] = None
        self._closed = False

    def open(self) -> 'HandKeypointExtractor':
        """Initialize the MediaPipe Hands model. Call once before detect()."""
        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=self.max_num_hands,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
            model_complexity=0,  # Lite model (faster on ARM CPU)
        )
        self._closed = False
        return self

    def close(self):
        """Release MediaPipe resources."""
        if self._hands is not None:
            self._hands.close()
            self._hands = None
        self._closed = True

    def detect(self, bgr: np.ndarray) -> Hand2DResult:
        """Run hand landmark detection on a BGR frame.

        :param bgr: (H, W, 3) BGR image
        :returns Hand2DResult with keypoints, handedness, confidence
        """
        if self._hands is None:
            raise RuntimeError("Extractor not opened. Call open() first.")

        t0 = time.time()

        # MediaPipe expects RGB
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._hands.process(rgb)

        elapsed_ms = (time.time() - t0) * 1000

        # Parse results
        handedness_list: List[str] = []
        handedness_conf: List[float] = []
        kps_list: List[np.ndarray] = []
        kps_conf: List[np.ndarray] = []
        world_list: List[np.ndarray] = []

        if results.multi_hand_landmarks:
            for i, landmarks in enumerate(results.multi_hand_landmarks):
                # 2D keypoints
                h, w = bgr.shape[:2]
                kp = np.array([[lm.x * w, lm.y * h] for lm in landmarks.landmark],
                              dtype=np.float32)  # (21, 2)
                kp_conf = np.array([lm.visibility for lm in landmarks.landmark],
                                   dtype=np.float32)  # (21,)

                kps_list.append(kp)
                kps_conf.append(kp_conf)

                # Handedness
                if results.multi_handedness:
                    hd = results.multi_handedness[i].classification[0]
                    handedness_list.append(hd.label)  # 'Left' or 'Right'
                    handedness_conf.append(hd.score)

                # World landmarks (3D, normalized)
                if results.multi_hand_world_landmarks:
                    wl = np.array([[lm.x, lm.y, lm.z]
                                   for lm in results.multi_hand_world_landmarks[i].landmark],
                                  dtype=np.float32)
                    world_list.append(wl)

        if kps_list:
            keypoints = np.stack(kps_list, axis=0)           # (N_hands, 21, 2)
            keypoints_conf = np.stack(kps_conf, axis=0)      # (N_hands, 21)
        else:
            keypoints = np.zeros((0, 21, 2), dtype=np.float32)
            keypoints_conf = np.zeros((0, 21), dtype=np.float32)

        world = np.stack(world_list, axis=0) if world_list else None

        return Hand2DResult(
            handedness=handedness_list,
            handedness_conf=handedness_conf,
            keypoints=keypoints,
            keypoints_conf=keypoints_conf,
            world_landmarks=world,
            elapsed_ms=elapsed_ms,
        )

    def detect_with_roi(self, bgr: np.ndarray,
                        roi_boxes: List[Tuple[int, int, int, int]]
                        ) -> Hand2DResult:
        """Run hand landmark detection on cropped hand ROIs.

        More efficient when ROIs are already known (e.g. from YOLO).

        :param bgr: full frame
        :param roi_boxes: list of (x1, y1, x2, y2) hand bounding boxes
        """
        if not roi_boxes:
            # Fall back to full-frame detection
            return self.detect(bgr)

        kps_list = []
        kps_conf = []
        world_list = []

        for (x1, y1, x2, y2) in roi_boxes:
            # Expand ROI slightly for context
            pad = int(0.15 * max(x2 - x1, y2 - y1))
            x1c = max(0, x1 - pad)
            y1c = max(0, y1 - pad)
            x2c = min(bgr.shape[1], x2 + pad)
            y2c = min(bgr.shape[0], y2 + pad)
            crop = bgr[y1c:y2c, x1c:x2c]

            if crop.size == 0:
                continue

            result = self.detect(crop)
            if result.keypoints.shape[0] > 0:
                # Map crop-local coordinates back to full frame
                result.keypoints[:, :, 0] += x1c
                result.keypoints[:, :, 1] += y1c
                kps_list.append(result.keypoints[0])
                kps_conf.append(result.keypoints_conf[0])
                if result.world_landmarks is not None:
                    world_list.append(result.world_landmarks[0])

        if kps_list:
            keypoints = np.stack(kps_list, axis=0)
            keypoints_conf = np.stack(kps_conf, axis=0)
        else:
            keypoints = np.zeros((0, 21, 2), dtype=np.float32)
            keypoints_conf = np.zeros((0, 21), dtype=np.float32)

        world = np.stack(world_list, axis=0) if world_list else None

        return Hand2DResult(
            handedness=[],
            handedness_conf=[],
            keypoints=keypoints,
            keypoints_conf=keypoints_conf,
            world_landmarks=world,
            elapsed_ms=0.0,
        )

    def __enter__(self):
        return self.open()

    def __exit__(self, *args):
        self.close()
