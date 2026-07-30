"""E1 Pipeline: camera → 2D hand keypoints → output.

Main entry point for Module E1. Captures frames, runs MediaPipe
hand landmark detection, and outputs standardized E1Output messages
ready for Module E2.

Usage:
    python e1_pipeline.py --display   # with visualization
    python e1_pipeline.py --fps 15    # limit to 15 FPS
"""

import sys
import os
import time
import argparse
import signal
import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from camera_capture import CameraCapture, Frame
from keypoint_2d import HandKeypointExtractor, Hand2DResult, E1Output, HandTrackerSimple

# MediaPipe hand connections for skeleton drawing
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),       # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),       # index
    (0, 9), (9, 10), (10, 11), (11, 12),  # middle
    (0, 13), (13, 14), (14, 15), (15, 16), # ring
    (0, 17), (17, 18), (18, 19), (19, 20), # pinky
    (5, 9), (9, 13), (13, 17),             # palm arch
]

# Colors for left/right hands
COLOR_LEFT = (255, 100, 50)   # orange-ish
COLOR_RIGHT = (50, 200, 100)  # green-ish


class E1Pipeline:
    """End-to-end 2D hand perception pipeline.

    Camera → MediaPipe Hands (skip-N) + optical flow tracking → structured output.

    In skip-N mode: runs expensive MediaPipe every `detect_every` frames;
    optical flow tracks keypoints in between for smooth 30 FPS output.
    """

    def __init__(self, ai_width: int = 640, ai_height: int = 640,
                 max_hands: int = 2, min_conf: float = 0.5,
                 detect_every: int = 1, target_fps: float = 0):
        """
        :param max_hands: max hands to detect (1 or 2)
        :param min_conf: minimum detection confidence
        :param detect_every: run MediaPipe every N frames (1 = every frame)
        :param target_fps: 0 = max speed, >0 = throttle to this FPS
        """
        self.camera = CameraCapture(ai_width=ai_width, ai_height=ai_height)
        self.extractor = HandKeypointExtractor(
            max_num_hands=max_hands,
            min_detection_confidence=min_conf,
            min_tracking_confidence=min_conf,
        )
        self.ai_width = ai_width
        self.ai_height = ai_height
        self.detect_every = detect_every
        self.target_fps = target_fps
        self._frame_interval = 1.0 / target_fps if target_fps > 0 else 0
        self._tracker = HandTrackerSimple()
        self._last_result: Hand2DResult = None

    def open(self):
        """Initialize camera and MediaPipe."""
        self.camera.open()
        self.extractor.open()
        return self

    def close(self):
        """Release all resources."""
        self.camera.close()
        self.extractor.close()

    def run(self, display: bool = False, max_frames: int = 0):
        """Main processing loop.

        :param display: show visualization window
        :param max_frames: 0 = infinite, else stop after N frames
        :yields E1Output for each processed frame
        """
        frame_count = 0
        start_time = time.time()
        last_frame_time = start_time

        print(f"E1 Pipeline: camera={self.ai_width}x{self.ai_height}, "
              f"max_hands={self.extractor.max_num_hands}, "
              f"detect_every={self.detect_every}")
        if display:
            cv2.namedWindow("E1 - Hand Perception", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("E1 - Hand Perception", 960, 960)

        try:
            while max_frames == 0 or frame_count < max_frames:
                loop_start = time.time()

                # FPS throttle
                if self._frame_interval > 0:
                    elapsed_since_last = loop_start - last_frame_time
                    if elapsed_since_last < self._frame_interval:
                        time.sleep(self._frame_interval - elapsed_since_last)
                        loop_start = time.time()

                # Capture frame
                frame = self.camera.get_frame()

                # Decide: run heavy MediaPipe or fast optical-flow tracking
                use_mp = (self.detect_every <= 1 or
                          frame_count % self.detect_every == 0)

                if use_mp:
                    hand_result = self.extractor.detect(frame.bgr)
                    self._tracker.update(frame.bgr, hand_result)
                    self._last_result = hand_result
                else:
                    # Optical flow tracking between MediaPipe frames
                    hand_result = self._tracker.track(frame.bgr)
                    hand_result.elapsed_ms = 0.0  # near-zero cost

                # Build output
                output = E1Output(
                    frame_id=frame.frame_id,
                    timestamp=frame.timestamp,
                    bgr=frame.bgr,
                    hand_results=hand_result,
                    fx=float(self.ai_width),
                    fy=float(self.ai_width),
                    cx=float(self.ai_width) / 2,
                    cy=float(self.ai_height) / 2,
                )

                frame_count += 1
                last_frame_time = time.time()

                # Display
                if display:
                    self._display(output, frame_count, start_time)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord('q'), 27):
                        break

                yield output

                # Periodic stats
                if frame_count % 30 == 0:
                    elapsed = time.time() - start_time
                    fps = frame_count / elapsed
                    print(f"  [E1] frame {frame_count}, "
                          f"{fps:.0f} FPS, "
                          f"hands={hand_result.keypoints.shape[0]}, "
                          f"mp_time={hand_result.elapsed_ms:.0f}ms")

        except KeyboardInterrupt:
            print("\n[E1] Interrupted by user")
        finally:
            if display:
                cv2.destroyAllWindows()
            print(f"[E1] Processed {frame_count} frames")

    def _display(self, output: E1Output, frame_count: int, start_time: float):
        """Draw hand landmarks and info overlay."""
        disp = output.bgr.copy()
        kps = output.hand_results.keypoints
        n_hands = kps.shape[0]

        # Draw skeleton for each hand
        for h in range(n_hands):
            kp = kps[h]  # (21, 2)

            # Determine color from handedness
            color = COLOR_RIGHT
            if output.hand_results.handedness:
                hd = output.hand_results.handedness[h] if h < len(output.hand_results.handedness) else 'Right'
                color = COLOR_LEFT if hd == 'Left' else COLOR_RIGHT

            # Draw connections
            for i, j in HAND_CONNECTIONS:
                if kp[i, 0] > 0 and kp[j, 0] > 0:
                    pt1 = tuple(kp[i].astype(int))
                    pt2 = tuple(kp[j].astype(int))
                    cv2.line(disp, pt1, pt2, color, 2, cv2.LINE_AA)

            # Draw landmarks
            for i in range(21):
                pt = tuple(kp[i].astype(int))
                cv2.circle(disp, pt, 3, color, -1, cv2.LINE_AA)

            # Label handedness
            if kp[0, 0] > 0:
                label = output.hand_results.handedness[h] if h < len(output.hand_results.handedness) else '?'
                wrist_pt = tuple(kp[0].astype(int))
                cv2.putText(disp, f"{label}",
                            (wrist_pt[0] + 5, wrist_pt[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # Overlay stats
        elapsed = time.time() - start_time
        fps = frame_count / elapsed if elapsed > 0 else 0
        mp_time = output.hand_results.elapsed_ms

        cv2.rectangle(disp, (0, 0), (disp.shape[1], 28), (20, 20, 20), -1)
        status = (f"E1 | Frame:{frame_count} | {fps:.0f}FPS | "
                  f"MediaPipe:{mp_time:.0f}ms | Hands:{n_hands}")
        cv2.putText(disp, status, (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

        cv2.imshow("E1 - Hand Perception", disp)


def main():
    parser = argparse.ArgumentParser(description="E1: 2D Hand Perception Pipeline")
    parser.add_argument("--display", action="store_true", help="Show visualization")
    parser.add_argument("--max-hands", type=int, default=2)
    parser.add_argument("--min-conf", type=float, default=0.5)
    parser.add_argument("--fps", type=float, default=0,
                        help="Target FPS (0 = max)")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="Stop after N frames (0 = infinite)")
    parser.add_argument("--ai-width", type=int, default=640)
    parser.add_argument("--ai-height", type=int, default=640)
    args = parser.parse_args()

    pipeline = E1Pipeline(
        ai_width=args.ai_width,
        ai_height=args.ai_height,
        max_hands=args.max_hands,
        min_conf=args.min_conf,
        target_fps=args.fps,
    )
    pipeline.open()

    try:
        for output in pipeline.run(display=args.display, max_frames=args.max_frames):
            # Module E2 will consume output here
            pass
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
