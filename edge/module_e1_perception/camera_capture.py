"""Camera capture wrapper for RDK X5 MIPI stereo camera (sc132gs).

Provides a simple frame iterator delivering BGR frames from the left
sensor of the stereo pair.
"""
import time
import numpy as np
import cv2
from dataclasses import dataclass
from typing import Optional

try:
    from hobot_vio import libsrcampy as srcampy
except ImportError:
    from hobot_vio_rdkx5 import libsrcampy as srcampy


@dataclass
class Frame:
    """A single camera frame with metadata."""
    bgr: np.ndarray          # BGR image (H, W, 3)
    timestamp: float         # seconds since epoch
    frame_id: int            # monotonic frame counter
    nv12: Optional[bytes] = None  # raw NV12 for BPU usage


class CameraCapture:
    """RDK X5 MIPI camera wrapper for sc132gs stereo sensor.

    Opens the left sensor, delivers BGR frames at the requested resolution.

    Usage:
        cam = CameraCapture(ai_width=640, ai_height=640)
        for frame in cam.stream():
            process(frame.bgr)
    """

    def __init__(self, cam_id: int = 0,
                 ai_width: int = 640, ai_height: int = 640,
                 sensor_w: int = 1280, sensor_h: int = 1088):
        """
        :param cam_id: camera device id (0 = first MIPI port)
        :param ai_width: output width for AI processing
        :param ai_height: output height for AI processing
        :param sensor_w: sensor capture width (raw)
        :param sensor_h: sensor capture height (raw)
        """
        self.cam_id = cam_id
        self.ai_width = ai_width
        self.ai_height = ai_height
        self.sensor_w = sensor_w
        self.sensor_h = sensor_h
        self._cam: Optional[srcampy.Camera] = None
        self._frame_id: int = 0

    def open(self) -> 'CameraCapture':
        """Open the camera. Returns self for context manager usage."""
        self._cam = srcampy.Camera()
        # open_cam(cam_id, disp_w, disp_h, [ai_w, ai_w], [ai_h, ai_h], img_w, img_h)
        self._cam.open_cam(
            self.cam_id,
            -1, -1,  # no display output
            [self.ai_width, self.ai_width],  # dual pipe: left + right AI resolution
            [self.ai_height, self.ai_height],
            self.sensor_w, self.sensor_h,
        )
        self._frame_id = 0
        # Warmup: discard first few frames
        for _ in range(5):
            self._cam.get_img(2, self.ai_width, self.ai_height)
        return self

    def close(self):
        """Close the camera."""
        if self._cam is not None:
            self._cam.close_cam()
            self._cam = None

    def get_frame(self, color: bool = True) -> Frame:
        """Capture a single frame.

        :param color: if True, convert NV12 to BGR (adds ~5-15ms).
                      If False, Y plane as grayscale only (fast).
        """
        if self._cam is None:
            raise RuntimeError("Camera not opened. Call open() first.")

        nv12_bytes = self._cam.get_img(2, self.ai_width, self.ai_height)
        H = self.ai_height
        W = self.ai_width

        if color:
            nv12_arr = np.frombuffer(nv12_bytes, dtype=np.uint8).reshape(
                (H + H // 2, W))
            bgr = cv2.cvtColor(nv12_arr, cv2.COLOR_YUV2BGR_NV12)
        else:
            # Fast path: extract Y plane directly (grayscale)
            y = np.frombuffer(nv12_bytes, dtype=np.uint8, count=H * W)
            y = y.reshape((H, W))
            bgr = cv2.cvtColor(y, cv2.COLOR_GRAY2BGR)

        frame = Frame(
            bgr=bgr,
            timestamp=time.time(),
            frame_id=self._frame_id,
            nv12=nv12_bytes,
        )
        self._frame_id += 1
        return frame

    def stream(self):
        """Generator yielding frames indefinitely. Stops on KeyboardInterrupt."""
        try:
            while True:
                yield self.get_frame()
        except KeyboardInterrupt:
            pass

    def __enter__(self):
        return self.open()

    def __exit__(self, *args):
        self.close()
