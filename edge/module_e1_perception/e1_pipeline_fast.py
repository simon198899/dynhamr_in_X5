"""E1 Fast Pipeline — threaded MediaPipe + optical flow tracking for smooth 30 FPS.

Architecture:
  Main thread: Camera → Optical Flow / latest MP result → Display  (never blocks)
  BG thread:   MediaPipe detection on latest frame (runs every ~200ms)
"""

import sys, os, time, threading, signal
import numpy as np, cv2
from camera_capture import CameraCapture
from keypoint_2d import HandKeypointExtractor, Hand2DResult, HandTrackerSimple, E1Output

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),
    (10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),
    (18,19),(19,20),(5,9),(9,13),(13,17),
]

class E1FastPipeline:
    """High-FPS 2D hand perception with async MediaPipe."""

    def __init__(self, ai_width=640, ai_height=640, max_hands=2, min_conf=0.5,
                 mp_interval_ms=200):
        self.ai_width = ai_width
        self.ai_height = ai_height
        self.mp_interval = mp_interval_ms / 1000.0  # seconds between MP runs

        self.camera = CameraCapture(ai_width=ai_width, ai_height=ai_height)
        self.extractor = HandKeypointExtractor(max_num_hands=max_hands,
                                                min_detection_confidence=min_conf)
        self.tracker = HandTrackerSimple()

        # Shared state between threads
        self._lock = threading.Lock()
        self._latest_mp_result = None   # Hand2DResult from MediaPipe
        self._latest_frame = None       # (bgr, timestamp) for BG thread
        self._mp_running = False
        self._mp_last_time = 0
        self._mp_count = 0
        self._should_stop = False
        self._bg_thread = None

    def open(self):
        self.camera.open()
        self.extractor.open()
        return self

    def close(self):
        self._should_stop = True
        if self._bg_thread:
            self._bg_thread.join(timeout=2.0)
        self.camera.close()
        self.extractor.close()

    def _bg_mp_worker(self):
        """Background thread: run MediaPipe on latest frame."""
        while not self._should_stop:
            now = time.time()
            if now - self._mp_last_time < self.mp_interval:
                time.sleep(0.01)
                continue

            # Grab latest frame
            with self._lock:
                if self._latest_frame is None:
                    time.sleep(0.01)
                    continue
                bgr, frame_id = self._latest_frame

            try:
                result = self.extractor.detect(bgr)
            except Exception as e:
                print("[MP BG] detection error: {}".format(e))
                time.sleep(0.1)
                continue

            # Update shared state and tracker
            with self._lock:
                self._latest_mp_result = result
                self.tracker.update(bgr, result)

            self._mp_last_time = time.time()
            self._mp_count += 1

    def start_bg(self):
        """Start background MediaPipe thread."""
        self._bg_thread = threading.Thread(target=self._bg_mp_worker, daemon=True)
        self._bg_thread.start()
        print("[BG] MediaPipe worker started (interval={}ms)".format(
            int(self.mp_interval * 1000)))

    def run(self, display=False, max_frames=0):
        """Main loop — camera + tracking + display, never blocked by MediaPipe."""
        self.start_bg()

        fc = 0; t0 = time.time()
        use_mp = False  # first frame: force MP

        if display:
            cv2.namedWindow("E1-Fast", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("E1-Fast", 960, 960)

        frame_interval = 1.0 / 30  # target 30 FPS display
        last_frame_time = 0

        while max_frames == 0 or fc < max_frames:
            # Throttle to ~30 FPS for smooth display
            now = time.time()
            if now - last_frame_time < frame_interval:
                time.sleep(max(0.001, frame_interval - (now - last_frame_time)))
            last_frame_time = time.time()

            # Capture
            frame = self.camera.get_frame()
            fc += 1

            # Feed latest frame to BG thread
            with self._lock:
                self._latest_frame = (frame.bgr.copy(), frame.frame_id)

            # Decide: use MP result or optical flow tracking
            with self._lock:
                mp_result = self._latest_mp_result
            use_mp = (mp_result is not None and fc == 1)

            if mp_result is not None:
                hand_result = mp_result
            else:
                # No MP result yet — try tracking from last known
                with self._lock:
                    hand_result = self.tracker.track(frame.bgr)

            # Build output
            output = E1Output(
                frame_id=frame.frame_id,
                timestamp=frame.timestamp,
                bgr=frame.bgr,
                hand_results=hand_result,
                fx=float(self.ai_width), fy=float(self.ai_width),
                cx=self.ai_width/2, cy=self.ai_height/2,
            )

            if display:
                self._display(output, fc, t0)

            yield output

            if fc % 60 == 0:
                elapsed = time.time() - t0
                with self._lock:
                    mp_count = self._mp_count
                print("  [E1] {}f {:.0f}FPS MP_done={} hands={}".format(
                    fc, fc/elapsed, mp_count, hand_result.keypoints.shape[0]))

        if display:
            cv2.destroyAllWindows()

    def _display(self, output, fc, t0):
        disp = output.bgr.copy()
        kps = output.hand_results.keypoints
        n_hands = kps.shape[0]

        for h in range(n_hands):
            kp = kps[h]
            color = (50, 200, 100)  # green
            for i, j in HAND_CONNECTIONS:
                if kp[i,0] > 0 and kp[j,0] > 0:
                    cv2.line(disp, tuple(kp[i].astype(int)),
                             tuple(kp[j].astype(int)), color, 2)
            for i in range(21):
                cv2.circle(disp, tuple(kp[i].astype(int)), 3, color, -1)
            if output.hand_results.handedness and h < len(output.hand_results.handedness):
                cv2.putText(disp, output.hand_results.handedness[h],
                            tuple(kp[0].astype(int)+[5,-10]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,200,50), 2)

        elapsed = time.time() - t0
        fps = fc / elapsed if elapsed > 0 else 0
        # Status bar top
        cv2.rectangle(disp, (0,0), (disp.shape[1],28), (20,20,20), -1)
        mode = "TRACK" if fc > 1 else "DETECT"
        status = "E1-Fast {}fps | MP:{}ms | {} | Hands:{}".format(
            int(fps), int(output.hand_results.elapsed_ms), mode, n_hands)
        cv2.putText(disp, status, (8,20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,255,0), 1)

        cv2.imshow("E1-Fast", disp)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            self._should_stop = True


if __name__ == "__main__":
    pipeline = E1FastPipeline(ai_width=640, ai_height=640, max_hands=2,
                               mp_interval_ms=200)
    pipeline.open()
    print("E1 Fast Pipeline — close window or Ctrl+C to stop")
    try:
        for output in pipeline.run(display=True):
            if pipeline._should_stop:
                break
    except KeyboardInterrupt:
        pass
    pipeline.close()
    print("Done.")
