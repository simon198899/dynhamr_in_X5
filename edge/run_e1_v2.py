#!/usr/bin/env python3
"""Run E1 v2 — async MP, 30+ FPS on HDMI."""
import sys, os
sys.path.insert(0, "/app/dynhamr/module_e1_perception")
from e1_pipeline_v2 import E1V2Pipeline

pipe = E1V2Pipeline(ai_width=320, ai_height=320, max_hands=2,
                     mp_hz=5, display_fps=30)
pipe.open()
print("E1 v2 running — 320x320, MP@5Hz — press 'q' or Ctrl+C", flush=True)
for out in pipe.run(display=True):
    if not pipe._running:
        break
pipe.close()
