import unittest

import numpy as np
from PIL import Image

from look_out_cv.metrics.metrics import ImageMetricsCalculator


class TestImageMetricsCalculator(unittest.TestCase):
    def test_calculate_blur_accepts_grayscale_shapes(self):
        rng = np.random.default_rng(42)
        gray = rng.integers(0, 256, size=(5, 5), dtype=np.uint8)
        alpha = rng.integers(0, 256, size=(5, 5), dtype=np.uint8)
        images = {
            "2D": gray,
            "single channel": gray[:, :, None],
            "RGB": np.repeat(gray[:, :, None], 3, axis=2),
            "PIL L": Image.fromarray(gray),
            "PIL LA": Image.fromarray(np.stack((gray, alpha), axis=2)),
            "gray and alpha": np.stack((gray, alpha), axis=2),
        }

        expected = ImageMetricsCalculator(gray).calculate_blur()
        for shape, image in images.items():
            with self.subTest(shape=shape):
                actual = ImageMetricsCalculator(image).calculate_blur()
                self.assertAlmostEqual(actual, expected)

    def test_calculate_blur_is_zero_for_flat_image(self):
        flat = np.full((5, 7), 200, dtype=np.uint8)
        self.assertEqual(ImageMetricsCalculator(flat).calculate_blur(), 0.0)
