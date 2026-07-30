"""E1 v2 — async MP + grayscale fast path + BGR only for display/MP.

Pipeline:
  Main thread (30+ FPS): Camera grayscale → Optical flow → Display BGR (sparse)
  BG thread (5 Hz):       Camera BGR → MediaPipe → update tracker state
"""

import sys, os, time, threading, signal
import numpy as np, cv2
from camera_capture import CameraCapture
from keypoint_2d import HandKeypointExtractor, Hand2DResult, HandTrackerSimple, E1Output

CONN = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),
        (10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),
        (18,19),(19,20),(5,9),(9,13),(13,17)]


class E1V2Pipeline:
    def __init__(self, ai_width=320, ai_height=320, max_hands=2, min_conf=0.5,
                 mp_hz=5, display_fps=30):
        self.W = ai_width
        self.H = ai_height
        self.mp_interval = 1.0 / mp_hz
        self.display_interval = 1.0 / display_fps

        self.camera = CameraCapture(ai_width=ai_width, ai_height=ai_height)
        self.extractor = HandKeypointExtractor(max_num_hands=max_hands,
                                                min_detection_confidence=min_conf)
        self.tracker = HandTrackerSimple()

        # Thread-safe state
        self._lk = threading.Lock()
        self._mp_result = None
        self._gray = None      # (H, W) latest grayscale frame for BG MP
        self._frame_id = 0
        self._mp_count = 0
        self._mp_last = 0
        self._running = True

    def open(self):
        self.camera.open()
        self.extractor.open()
        return self

    def close(self):
        self._running = False
        self.camera.close()
        self.extractor.close()

    def _mp_worker(self):
        """BG: run MP on latest full BGR frame every mp_interval."""
        while self._running:
            if time.time() - self._mp_last < self.mp_interval:
                time.sleep(0.01)
                continue

            # Capture with color=True to get BGR for MP
            t0 = time.time()
            frame = self.camera.get_frame(color=True)

            try:
                result = self.extractor.detect(frame.bgr)
            except:
                time.sleep(0.05)
                continue

            mp_ms = (time.time() - t0) * 1000

            with self._lk:
                self._mp_result = result
                self.tracker.update(frame.bgr, result)
                self._gray = frame.bgr.copy()  # keep BGR for tracker init

            self._mp_last = time.time()
            self._mp_count += 1

    def run(self, display=False, max_frames=0):
        # Start BG MP thread
        t = threading.Thread(target=self._mp_worker, daemon=True)
        t.start()
        print("[E1 v2] MP worker started ({}Hz)".format(int(1/self.mp_interval)), flush=True)

        if display:
            cv2.namedWindow("E1-Hands", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("E1-Hands", 960, 960)

        fc = 0
        t0 = time.time()
        last_disp = 0
        frame_times = []

        try:
            while max_frames == 0 or fc < max_frames:
                t_frame = time.time()

                # Fast path: grayscale capture
                frame = self.camera.get_frame(color=False)
                fc += 1

                # Get latest MP result (with lock)
                with self._lk:
                    mp_r = self._mp_result

                if mp_r is not None:
                    hand_result = mp_r
                    result_kind = "mp"
                else:
                    hand_result = self.tracker.track(frame.bgr)
                    result_kind = "track"

                frame_ms = (time.time() - t_frame) * 1000
                frame_times.append(frame_ms)

                # Build output
                output = E1Output(
                    frame_id=frame.frame_id, timestamp=frame.timestamp,
                    bgr=frame.bgr, hand_results=hand_result,
                    fx=float(self.W), fy=float(self.W),
                    cx=self.W/2, cy=self.H/2,
                )

                # Display at display_fps (not every frame)
                if display and time.time() - last_disp > self.display_interval:
                    self._draw(output, fc, t0, result_kind)
                    last_disp = time.time()
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord('q'), 27):
                        break

                yield output

                if fc % 90 == 0:  # log every ~3s
                    elapsed = time.time() - t0
                    avg_ms = np.mean(frame_times[-60:]) if frame_times else 0
                    print("  [E1 v2] {}f {:.0f}FPS avg:{:.1f}ms mp_runs:{} hands:{}".format(
                        fc, fc/elapsed, avg_ms, self._mp_count,
                        hand_result.keypoints.shape[0]), flush=True)

        finally:
            self._running = False
            if display:
                cv2.destroyAllWindows()
            elapsed = time.time() - t0
            avg_ms = np.mean(frame_times) if frame_times else 0
            print("[E1 v2] Done: {}f in {:.1f}s {:.0f}FPS avg:{:.1f}ms".format(
                fc, elapsed, fc/max(elapsed,0.01), avg_ms), flush=True)

    def _draw(self, output, fc, t0, result_kind):
        # Convert grayscale to BGR for display
        gray = output.bgr[:,:,0]
        disp = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        kps = output.hand_results.keypoints
        for h in range(kps.shape[0]):
            kp = kps[h]
            color = (50, 255, 100)
            for i, j in CONN:
                if kp[i,0] > 0 and kp[j,0] > 0:
                    cv2.line(disp, tuple(kp[i].astype(int)),
                             tuple(kp[j].astype(int)), color, 2)
            for i in range(21):
                cv2.circle(disp, tuple(kp[i].astype(int)), 3, color, -1)

        elapsed = time.time() - t0
        fps = fc / elapsed if elapsed > 0 else 0
        cv2.rectangle(disp, (0,0), (disp.shape[1],28), (20,20,20), -1)
        status = "E1 v2 {}FPS {} {}MP hands:{}".format(
            int(fps), result_kind, self._mp_count, kps.shape[0])
        cv2.putText(disp, status, (8,20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0,255,0), 1)
        cv2.imshow("E1-Hands", disp)
