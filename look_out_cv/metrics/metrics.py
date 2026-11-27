"""Per-image quality metrics.

Blur is the variance of the Laplacian, done in NumPy so OpenCV isn't needed.
For a grayscale image it matches ``cv2.Laplacian(gray, cv2.CV_64F).var()``,
including how the edges are mirrored.
"""
from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image

from look_out_cv.metrics_types import CVMetrics


_METRIC_METHOD_NAMES = {
    CVMetrics.ORIENTATION: "calculate_orientation_type",
}

_LAPLACIAN_KERNEL = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)

# ITU-R 601 luma, same weights as cv2.COLOR_RGB2GRAY
_LUMA_WEIGHTS = np.array([0.299, 0.587, 0.114])


def resolve_metric_method_name(metric: CVMetrics) -> str:
    return _METRIC_METHOD_NAMES.get(metric, f"calculate_{metric.value}")


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.astype(np.float64)
    if image.ndim == 3:
        if image.shape[2] == 1 or image.shape[2] == 2:
            return image[:, :, 0].astype(np.float64)
        if image.shape[2] == 3 or image.shape[2] == 4:
            return image[:, :, :3].astype(np.float64) @ _LUMA_WEIGHTS
    raise ValueError("Unsupported image dimensions for grayscale conversion")


def _convolve2d(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    kh, kw = kernel.shape
    # "reflect" mirrors without repeating the edge pixel, like OpenCV's default border
    padded = np.pad(image, ((kh // 2, kh // 2), (kw // 2, kw // 2)), mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw))
    return np.einsum("ijkl,kl->ij", windows, kernel)


class ImageMetricsCalculator:
    def __init__(self, image: Union[Image.Image, np.ndarray, str, Path]):
        self.image = self._prepare_image(image)

    @staticmethod
    def _prepare_image(image: Union[Image.Image, np.ndarray, str, Path]) -> np.ndarray:
        if isinstance(image, Image.Image):
            return np.asarray(image)

        if isinstance(image, np.ndarray):
            return image[:, :, None] if image.ndim == 2 else image

        if isinstance(image, (str, Path)):
            return np.asarray(Image.open(image))

        raise TypeError(f"Unsupported image type: {type(image)!r}")

    def calculate_contrast(self) -> float:
        return float(np.std(self.image))

    def calculate_blur(self) -> float:
        """Variance of the Laplacian. Higher means sharper."""
        gray = _to_grayscale(self.image)
        laplacian = _convolve2d(gray, _LAPLACIAN_KERNEL)
        return float(np.var(laplacian))

    def calculate_orientation_type(self) -> float:
        height, width = self.image.shape[:2]
        if height > width:
            return 0.0
        if width > height:
            return 1.0
        return 0.5

    def calculate_brightness(self) -> float:
        return float(np.mean(self.image))
