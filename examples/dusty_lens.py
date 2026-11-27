"""Simulate a camera lens slowly gathering dust, then running the drift detection.

Confidence values are made up to mock a detector struggling with soft frames;
blur and brightness are measured from the frames.
"""
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from look_out_cv import ClassificationLogger, CVMetrics, DriftDetector

FRAMES = 400
DUST_STARTS = 200
MAX_BLUR_RADIUS = 2.0


def loading_dock(rng):
    """Grey scene with random boxes, so there are plenty of edges to lose."""
    scene = Image.new("L", (320, 240), 90)
    draw = ImageDraw.Draw(scene)
    for _ in range(60):
        x, y = int(rng.integers(0, 300)), int(rng.integers(0, 220))
        w, h = (int(v) for v in rng.integers(10, 60, size=2))
        # stays below 255 / 1.15 so the lighting gain never clips
        draw.rectangle([x, y, x + w, y + h], fill=int(rng.integers(20, 220)))
    return scene


def main():
    rng = np.random.default_rng(0)
    scene = loading_dock(rng)

    with tempfile.TemporaryDirectory() as logs_dir:
        with ClassificationLogger(
            "dock_cam",
            enabled_metrics=[CVMetrics.BLUR, CVMetrics.BRIGHTNESS],
            logs_dir=logs_dir,
            buffer_size=50,
        ) as logger:
            for i in range(FRAMES):
                dust = max(0, i - DUST_STARTS) / (FRAMES - DUST_STARTS)
                frame = scene.filter(ImageFilter.GaussianBlur(MAX_BLUR_RADIUS * dust))
                gain = rng.uniform(0.85, 1.15)
                logger.log_prediction(
                    image=np.asarray(frame) * gain,
                    image_name=f"frame_{i:04d}",
                    pred_class="box",
                    confidence=0.9 - 0.3 * dust + rng.normal(0, 0.02),
                )

        print(DriftDetector("dock_cam", logs_dir=logs_dir).detect())


if __name__ == "__main__":
    main()
