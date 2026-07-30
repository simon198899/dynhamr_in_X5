"""E1 v3 — smooth tracking with shared-frame MP correction.

Architecture:
  Main thread (60 FPS):  cam.get_img() → extract Y (1ms) → tracker.track() → display
  BG thread  (5 Hz):     read shared NV12 → NV12→BGR (15ms) → MP.detect (~174ms) → tracker.update()

Both threads share a single NV12 buffer — only main thread captures from camera.
This eliminates frame contention and keeps MP output accurate.
"""

import sys, os, time, threading
import numpy as np, cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera_capture import CameraCapture
from keypoint_2d import HandKeypointExtractor, HandTrackerSimple, Hand2DResult, E1Output

CONN = [(0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),(0,9),(9,10),
        (10,11),(11,12),(0,13),(13,14),(14,15),(15,16),(0,17),(17,18),
        (18,19),(19,20),(5,9),(9,13),(13,17)]


class E1V3Pipeline:
    def __init__(self, ai_w=320, ai_h=320, max_hands=2, min_conf=0.5,
                 mp_hz=5, disp_fps=30):
        self.W, self.H = ai_w, ai_h
        self.mp_sleep = 1.0 / mp_hz
        self.disp_interval = 1.0 / disp_fps

        self.camera = CameraCapture(ai_width=ai_w, ai_height=ai_h)
        self.extractor = HandKeypointExtractor(max_num_hands=max_hands,
                                                min_detection_confidence=min_conf)
        self.tracker = HandTrackerSimple()

        # Shared NV12 buffer: main thread writes, MP thread reads
        self._lk = threading.Lock()
        self._shared_nv12 = None   # (nv12_bytes, frame_id)
        self._mp_done = 0
        self._running = True

    def open(self):
        self.camera.open()
        self.extractor.open()
        return self

    def close(self):
        self._running = False
        self.camera.close()
        self.extractor.close()

    def _nv12_to_bgr(self, nv12_bytes):
        """Convert NV12 bytes to BGR, keeping ARGB for MediaPipe."""
        arr = np.frombuffer(nv12_bytes, dtype=np.uint8).reshape(
            (self.H + self.H // 2, self.W))
        return cv2.cvtColor(arr, cv2.COLOR_YUV2BGR_NV12)

    def _mp_worker(self):
        """BG: reads shared NV12, runs MP, updates tracker."""
        while self._running:
            # Get latest NV12 frame from main thread
            with self._lk:
                if self._shared_nv12 is None:
                    time.sleep(0.02)
                    continue
                nv12 = self._shared_nv12

            # Convert NV12→BGR (only MP thread does this expensive op)
            bgr = self._nv12_to_bgr(nv12)

            try:
                result = self.extractor.detect(bgr)
            except:
                time.sleep(self.mp_sleep)
                continue

            # Update tracker reference with MP result
            with self._lk:
                self.tracker.update(bgr, result)
            self._mp_done += 1

            time.sleep(self.mp_sleep)

    def run(self, display=False, max_frames=0):
        t = threading.Thread(target=self._mp_worker, daemon=True)
        t.start()

        if display:
            cv2.namedWindow("E1-v3", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("E1-v3", 960, 960)

        fc = 0; t0 = time.time(); last_disp = 0
        frame_ms = []

        try:
            while max_frames == 0 or fc < max_frames:
                t_frame = time.time()

                # 1. Capture NV12 (main thread only)
                nv12 = self.camera._cam.get_img(2, self.W, self.H)

                # 2. Share NV12 with MP thread (copy-free: just the bytes ref)
                with self._lk:
                    self._shared_nv12 = nv12

                # 3. Fast Y-extract for grayscale display (1ms)
                y = np.frombuffer(nv12, dtype=np.uint8, count=self.W * self.H)
                gray = y.reshape((self.H, self.W))
                bgr_gray = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

                # 4. ALWAYS use tracker (optical flow from last MP reference)
                #    This is always sub-ms, never stale
                with self._lk:
                    hand_result = self.tracker.track(bgr_gray)

                frame_ms.append((time.time() - t_frame) * 1000)
                fc += 1

                output = E1Output(
                    frame_id=fc, timestamp=time.time(),
                    bgr=bgr_gray, hand_results=hand_result,
                    fx=float(self.W), fy=float(self.W),
                    cx=self.W/2, cy=self.H/2,
                )

                if display and time.time() - last_disp > self.disp_interval:
                    self._draw(output, fc, t0)
                    last_disp = time.time()
                    if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                        break

                yield output

                if fc % 90 == 0:
                    e = time.time() - t0
                    avg = np.mean(frame_ms[-60:])
                    print("[E1 v3] {}f {:.0f}FPS {:.1f}ms MP:{} hands:{}".format(
                        fc, fc/e, avg, self._mp_done,
                        hand_result.keypoints.shape[0]), flush=True)

        finally:
            self._running = False
            if display:
                cv2.destroyAllWindows()
            e = time.time() - t0
            print("[E1 v3] {}f {:.1f}s {:.0f}FPS MP:{}".format(
                fc, e, fc/max(e,0.001), self._mp_done), flush=True)

    def _draw(self, output, fc, t0):
        disp = output.bgr.copy()
        kps = output.hand_results.keypoints
        for h in range(kps.shape[0]):
            kp = kps[h]
            for i, j in CONN:
                if kp[i,0] > 0 and kp[j,0] > 0:
                    cv2.line(disp, tuple(kp[i].astype(int)),
                             tuple(kp[j].astype(int)), (50,255,100), 2)
            for i in range(21):
                cv2.circle(disp, tuple(kp[i].astype(int)), 3, (50,255,100), -1)

        fps = fc / max(time.time()-t0, 0.001)
        cv2.rectangle(disp, (0,0), (disp.shape[1],28), (20,20,20), -1)
        cv2.putText(disp, "E1 v3 {}FPS MP:{} hands:{}".format(
            int(fps), self._mp_done, kps.shape[0]),
            (8,20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,255,0), 1)
        cv2.imshow("E1-v3", disp)
