"""Decaying crowd density heatmap accumulated from feet coordinates."""
from collections.abc import Sequence
import cv2
import numpy as np


def _make_disk(radius: int) -> np.ndarray:
    size = 2 * radius + 1
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    disk = np.zeros((size, size), dtype=np.float32)
    disk[x * x + y * y <= radius * radius] = 1.0
    return disk


class Heatmap:
    """Accumulates feet points with exponential decay, Gaussian blur, and colormap overlay."""

    def __init__(
        self,
        decay: float = 0.92,
        blur_ksize: int = 41,
        alpha: float = 0.45,
        point_radius: int = 10,
        work_width: int = 320,
    ) -> None:
        self.decay = float(decay)
        self.blur_ksize = max(3, int(blur_ksize) | 1)
        self.alpha = float(np.clip(alpha, 0.0, 1.0))
        self.point_radius = max(1, int(point_radius))
        self.work_width = max(64, int(work_width))
        self._disk = _make_disk(self.point_radius)
        self._grid: np.ndarray | None = None
        self._last_norm: np.ndarray | None = None

    def reset(self) -> None:
        """Clear accumulated heatmap grid when looping a video."""
        self._grid = None
        self._last_norm = None

    def update(self, points: Sequence[tuple[float, float]], width: int, height: int) -> np.ndarray:
        """Decay existing heatmap and accumulate new feet points for (width, height)."""
        if self._grid is None or self._grid.shape != (height, width):
            self._grid = np.zeros((height, width), dtype=np.float32)
        else:
            self._grid *= self.decay

        r = self.point_radius
        for x, y in points:
            ix, iy = int(round(x)), int(round(y))
            if ix < 0 or ix >= width or iy < 0 or iy >= height:
                continue
            x0, x1 = max(0, ix - r), min(width, ix + r + 1)
            y0, y1 = max(0, iy - r), min(height, iy + r + 1)
            dx0, dx1 = x0 - (ix - r), (2 * r + 1) - ((ix + r + 1) - x1)
            dy0, dy1 = y0 - (iy - r), (2 * r + 1) - ((iy + r + 1) - y1)
            self._grid[y0:y1, x0:x1] += self._disk[dy0:dy1, dx0:dx1]

        return self._grid

    def _blend_norm(self, frame: np.ndarray, norm_small: np.ndarray, h: int, w: int) -> np.ndarray:
        sh, sw = norm_small.shape[:2]
        heat_u8 = (norm_small * 255.0).astype(np.uint8)
        colored = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
        if (sh, sw) != (h, w):
            norm = cv2.resize(norm_small, (w, h), interpolation=cv2.INTER_LINEAR)
            colored = cv2.resize(colored, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            norm = norm_small
        self._last_norm = norm

        w_alpha = norm * np.float32(self.alpha)
        inv_alpha = 1.0 - w_alpha
        return cv2.blendLinear(frame, colored, inv_alpha, w_alpha)

    def overlay(
        self,
        frame: np.ndarray,
        points: Sequence[tuple[float, float]] | None = None,
        density_map: np.ndarray | None = None,
    ) -> np.ndarray:
        """Update with points or a precomputed density_map and blend colormap onto a copy of frame."""
        h, w = frame.shape[:2]
        if density_map is not None:
            d = np.maximum(np.asarray(density_map, dtype=np.float32), 0.0)
            if w > self.work_width:
                sw = self.work_width
                sh = max(1, int(round(h * sw / w)))
                d_work = cv2.resize(d, (sw, sh), interpolation=cv2.INTER_LINEAR)
            else:
                d_work = cv2.resize(d, (w, h), interpolation=cv2.INTER_LINEAR) if d.shape != (h, w) else d
            peak = float(d_work.max())
            if peak <= 1e-6:
                self._last_norm = np.zeros((h, w), dtype=np.float32)
                return frame.copy()
            norm_small = np.clip(d_work / max(peak, 1e-4), 0.0, 1.0)
            return self._blend_norm(frame, norm_small, h, w)

        if points is not None:
            self.update(points, w, h)

        if self._grid is None or self._grid.shape != (h, w) or float(self._grid.max()) <= 1e-6:
            self._last_norm = np.zeros((h, w), dtype=np.float32)
            return frame.copy()

        if w > self.work_width:
            scale = self.work_width / float(w)
            sw = self.work_width
            sh = max(1, int(round(h * scale)))
            grid_work = cv2.resize(self._grid, (sw, sh), interpolation=cv2.INTER_AREA)
            ksize = max(3, int(round(self.blur_ksize * scale)) | 1)
        else:
            grid_work = self._grid
            ksize = self.blur_ksize

        blurred = cv2.GaussianBlur(grid_work, (ksize, ksize), 0)
        peak = float(blurred.max())
        if peak <= 1e-6:
            self._last_norm = np.zeros((h, w), dtype=np.float32)
            return frame.copy()

        norm_small = np.clip(blurred / max(peak, 0.05), 0.0, 1.0)
        return self._blend_norm(frame, norm_small, h, w)

    def zone_intensities(self, zone_masks: dict[str, np.ndarray]) -> tuple[dict[str, float], str | None]:
        """Return (per_zone_mean_intensity, hottest_zone_name) from the latest heatmap/density."""
        if self._last_norm is None:
            return {z: 0.0 for z in zone_masks}, None
        intensities: dict[str, float] = {}
        for name, mask in zone_masks.items():
            if mask.any() and mask.shape == self._last_norm.shape:
                intensities[name] = round(float(self._last_norm[mask].mean()), 4)
            else:
                intensities[name] = 0.0
        hottest = max(intensities, key=lambda k: intensities[k]) if intensities else None
        if hottest is not None and intensities[hottest] <= 0.0:
            hottest = None
        return intensities, hottest
