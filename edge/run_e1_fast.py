#!/usr/bin/env python3
"""Run E1 Fast — async MP, smooth 30 FPS display on HDMI."""
import sys, os, signal
sys.path.insert(0, "/app/dynhamr/module_e1_perception")
from e1_pipeline_fast import E1FastPipeline

pipeline = E1FastPipeline(ai_width=640, ai_height=640, max_hands=2,
                           mp_interval_ms=200)
pipeline.open()
print("E1 Fast running — press Ctrl+C or 'q' in window to stop")

try:
    for output in pipeline.run(display=True):
        if pipeline._should_stop:
            break
except KeyboardInterrupt:
    pass
pipeline.close()
print("E1 stopped.")
