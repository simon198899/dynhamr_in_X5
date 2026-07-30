#!/usr/bin/env python3
"""E1 v3 — smooth + fast + low latency."""
import sys, os
sys.path.insert(0, "/app/dynhamr/module_e1_perception")
from e1_pipeline_v3 import E1V3Pipeline

pipe = E1V3Pipeline(ai_w=320, ai_h=320, max_hands=2, mp_hz=5, disp_fps=30)
pipe.open()
print("E1 v3 — smooth tracking. q/Ctrl+C to stop.", flush=True)
for out in pipe.run(display=True):
    if not pipe._running:
        break
pipe.close()
