"""Dense optical flow analysis per zone for crowd speed, chaos, and stampede cues."""
from dataclasses import dataclass
import time
import cv2
import numpy as np


@dataclass(frozen=True)
class FlowStats:
    mean_mag: float = 0.0
    entropy: float = 0.0
    stampede: float = 0.0
    mean_dx: float = 0.0
    mean_dy: float = 0.0


class OpticalFlowAnalyzer:
    """Computes Farneback optical flow on a downscaled grayscale frame at a fixed time step."""

    def __init__(
        self,
        zones: dict[str, list[tuple[float, float]]],
        target_width: int = 480,
        interval_s: float = 0.25,
        every_n_frames: int | None = None,
        mag_thresh: float = 1.2,
        direction_bins: int = 8,
        common_dir_tol_rad: float = np.pi / 4,
    ) -> None:
        self._zones = zones
        self._target_width = max(32, int(target_width))
        self._interval_s = max(0.0, float(interval_s))
        self._every_n = max(1, int(every_n_frames)) if every_n_frames is not None else None
        self._mag_thresh = float(mag_thresh)
        self._bins = max(2, int(direction_bins))
        self._dir_tol = float(common_dir_tol_rad)

        self._prev_gray: np.ndarray | None = None
        self._prev_idx: int = 0
        self._prev_ts: float | None = None
        self._frame_idx: int = 0
        self._mask_shape: tuple[int, int] | None = None
        self._masks: dict[str, np.ndarray] = {}
        self._last: dict[str, FlowStats] = {z: FlowStats() for z in zones}

    def reset(self) -> None:
        """Clear previous optical flow frames and cached stats when looping a video."""
        self._prev_gray = None
        self._prev_idx = 0
        self._prev_ts = None
        self._frame_idx = 0
        self._last = {z: FlowStats() for z in self._zones}

    def _to_downscaled_gray(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        h, w = gray.shape[:2]
        if w > self._target_width:
            new_h = max(1, int(round(h * self._target_width / w)))
            gray = cv2.resize(gray, (self._target_width, new_h), interpolation=cv2.INTER_AREA)
        return gray

    def _ensure_masks(self, h: int, w: int) -> None:
        if self._mask_shape == (h, w):
            return
        self._mask_shape = (h, w)
        self._masks = {}
        for name, poly in self._zones.items():
            mask = np.zeros((h, w), dtype=np.uint8)
            pts = np.array([(int(round(px * w)), int(round(py * h))) for px, py in poly], dtype=np.int32)
            if len(pts) >= 3:
                cv2.fillPoly(mask, [pts], 1)
            self._masks[name] = mask.astype(bool)

    def _zone_stats(
        self,
        dx: np.ndarray,
        dy: np.ndarray,
        mag: np.ndarray,
        ang: np.ndarray,
        mask: np.ndarray,
    ) -> FlowStats:
        if not mask.any():
            return FlowStats()
        z_mag = mag[mask]
        z_ang = ang[mask]
        mean_mag = float(z_mag.mean())
        mean_dx = float(dx[mask].mean())
        mean_dy = float(dy[mask].mean())

        moving = z_mag > self._mag_thresh
        if not moving.any():
            return FlowStats(
                mean_mag=mean_mag, entropy=0.0, stampede=0.0, mean_dx=mean_dx, mean_dy=mean_dy
            )

        moving_ang = z_ang[moving]
        hist, _ = np.histogram(moving_ang, bins=self._bins, range=(0.0, 2.0 * np.pi))
        total = int(hist.sum())
        if total == 0:
            return FlowStats(
                mean_mag=mean_mag, entropy=0.0, stampede=0.0, mean_dx=mean_dx, mean_dy=mean_dy
            )

        probs = hist[hist > 0] / total
        raw_entropy = -float(np.sum(probs * np.log2(probs)))
        entropy = raw_entropy / float(np.log2(self._bins))

        dom_bin = int(np.argmax(hist))
        dom_ang = (dom_bin + 0.5) * (2.0 * np.pi / self._bins)
        diff = np.abs((moving_ang - dom_ang + np.pi) % (2.0 * np.pi) - np.pi)
        common_moving = int(np.sum(diff <= self._dir_tol))
        stampede = float(common_moving / z_mag.size)
        return FlowStats(
            mean_mag=mean_mag,
            entropy=entropy,
            stampede=stampede,
            mean_dx=mean_dx,
            mean_dy=mean_dy,
        )

    def update(self, frame: np.ndarray, now: float | None = None) -> dict[str, FlowStats]:
        """Compute or return cached per-zone optical flow statistics (px/s when timed)."""
        gray = self._to_downscaled_gray(frame)
        h, w = gray.shape[:2]
        self._ensure_masks(h, w)

        idx = self._frame_idx
        self._frame_idx += 1

        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            self._prev_idx = idx
            self._prev_ts = now if now is not None else time.monotonic()
            return dict(self._last)

        if self._every_n is not None:
            if idx % self._every_n != 0:
                return dict(self._last)
            if now is not None and self._prev_ts is not None:
                denom = max(now - self._prev_ts, 1e-3)
            else:
                denom = float(max(1, idx - self._prev_idx))
            cur_ts = now
        else:
            cur_ts = now if now is not None else time.monotonic()
            assert self._prev_ts is not None
            dt = cur_ts - self._prev_ts
            if dt < self._interval_s:
                return dict(self._last)
            denom = max(dt, 1e-3)

        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
        )
        flow = flow / float(denom)
        dx, dy = flow[..., 0], flow[..., 1]
        mag, ang = cv2.cartToPolar(dx, dy)

        self._last = {
            name: self._zone_stats(dx, dy, mag, ang, mask) for name, mask in self._masks.items()
        }
        self._prev_gray = gray
        self._prev_idx = idx
        self._prev_ts = cur_ts
        return dict(self._last)
