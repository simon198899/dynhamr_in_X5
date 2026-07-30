#!/usr/bin/env python3
"""Pure E1 benchmark — no display, just measure pipeline throughput."""
import sys, os, time, threading
sys.path.insert(0, "/app/dynhamr/module_e1_perception")
import numpy as np, cv2
from camera_capture import CameraCapture
from keypoint_2d import HandKeypointExtractor, HandTrackerSimple

W, H = 320, 320  # smaller = faster detection

cam = CameraCapture(ai_width=W, ai_height=H)
cam.open()
ext = HandKeypointExtractor(max_num_hands=2, min_detection_confidence=0.5)
ext.open()
tracker = HandTrackerSimple()

# Shared state for async MP
lock = threading.Lock()
latest_mp = None
latest_frame = None
mp_count = 0
stop = False

def mp_worker():
    global latest_mp, latest_frame, mp_count, stop
    while not stop:
        with lock:
            if latest_frame is None:
                time.sleep(0.005)
                continue
            bgr = latest_frame.copy()
        t0 = time.time()
        result = ext.detect(bgr)
        mp_ms = (time.time() - t0) * 1000
        with lock:
            latest_mp = result
            tracker.update(bgr, result)
        mp_count += 1
        # sleep so MP runs at ~5Hz (200ms intervals)
        time.sleep(0.18)

# Warmup
frame = cam.get_frame()
_ = ext.detect(frame.bgr)
tracker.update(frame.bgr, _)

# Start async MP
threading.Thread(target=mp_worker, daemon=True).start()

# Benchmark
N = 300
times = []
mp_times = []
track_times = []

print("Running {} frames benchmark...".format(N), flush=True)
t0 = time.time()
for i in range(N):
    t_frame = time.time()
    frame = cam.get_frame()
    cam_ms = (time.time() - t_frame) * 1000

    with lock:
        latest_frame = (frame.bgr.copy(), i)

    if latest_mp is not None:
        result = latest_mp
        t_calc = (time.time() - t_frame) * 1000
        mp_times.append(t_calc)
    else:
        t_track = time.time()
        result = tracker.track(frame.bgr)
        track_ms = (time.time() - t_track) * 1000
        track_times.append(track_ms)

    total_ms = (time.time() - t_frame) * 1000
    times.append(total_ms)

    if i % 60 == 0 and i > 0:
        elapsed = time.time() - t0
        fps = i / elapsed
        avg = np.mean(times[-30:])
        print("  [{}/{}] {:.1f}FPS  frame:{:.1f}ms  track:{:.1f}ms  mp_runs:{}".format(
            i, N, fps, avg, np.mean(track_times) if track_times else 0, mp_count),
            flush=True)

elapsed = time.time() - t0
stop = True
cam.close()
ext.close()

print("\n=== E1 Benchmark Results ===", flush=True)
print("Frames: {} in {:.1f}s".format(N, elapsed), flush=True)
print("Pipeline FPS: {:.1f}".format(N / elapsed), flush=True)
print("Frame times: mean={:.1f}ms min={:.1f}ms max={:.1f}ms".format(
    np.mean(times), np.min(times), np.max(times)), flush=True)
if track_times:
    print("Optical flow: mean={:.1f}ms".format(np.mean(track_times)), flush=True)
print("MP detections completed: {} ({} runs/s)".format(
    mp_count, mp_count / elapsed), flush=True)
