#!/usr/bin/env python3
"""
Measures CPU cost of the Vosk constrained-grammar local wake-word spotter
(which runs ONLY while Berry is in PAUSED power state).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from agent.power import LocalWakeWordSpotter


def main():
    woke = []
    spotter = LocalWakeWordSpotter(on_wake=lambda p: woke.append(p), auto_download=True)
    if not spotter.start():
        print("Vosk model unavailable; cannot measure CPU.")
        sys.exit(1)

    # Stream 5 seconds of real-time 32 ms 16 kHz audio chunks and measure process CPU time
    rng = np.random.default_rng(0)
    chunk = (rng.normal(0, 0.01, 512).astype(np.float32) * 32767).astype(np.int16).tobytes()
    n_chunks = int(5.0 / 0.032)

    cpu0 = time.process_time()
    wall0 = time.perf_counter()
    for _ in range(n_chunks):
        spotter.feed_audio(chunk)
        time.sleep(0.032)
    wall = time.perf_counter() - wall0
    cpu = time.process_time() - cpu0
    spotter.stop()

    cpu_pct_1core = (cpu / max(wall, 1e-6)) * 100.0
    cpu_pct_4core = cpu_pct_1core / (os.cpu_count() or 4)
    print(f"Vosk constrained-grammar wake spotter (PAUSED-only):")
    print(f"  Wall time: {wall:.2f}s | Process CPU time: {cpu:.3f}s")
    print(f"  CPU usage: {cpu_pct_1core:.1f}% of 1 core ({cpu_pct_4core:.2f}% total Pi 5 CPU)")


if __name__ == "__main__":
    main()
