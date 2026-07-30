#!/usr/bin/env python3
"""E1实时显示 — 相机 + MediaPipe手部关键点检测"""
import sys, os, signal
sys.path.insert(0, "/app/dynhamr/module_e1_perception")

from e1_pipeline import E1Pipeline

running = True
def on_stop(sig, frame):
    global running; running = False

signal.signal(signal.SIGINT, on_stop)
signal.signal(signal.SIGTERM, on_stop)

pipeline = E1Pipeline(
    ai_width=640, ai_height=640,
    max_hands=2, min_conf=0.5,
    detect_every=3,        # 每3帧跑一次MediaPipe, 中间光流追踪 ≈ 15FPS
    target_fps=0,
)
pipeline.open()

print("E1 running on HDMI — press 'q' or Ctrl+C to stop")
for output in pipeline.run(display=True):
    if not running:
        break

pipeline.close()
print("E1 stopped.")
