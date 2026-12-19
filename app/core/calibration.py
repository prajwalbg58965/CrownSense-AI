"""Camera ground-plane calibration via 4-point homography or 2-point reference scale."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import cv2
import numpy as np


@dataclass
class CalibrationProfile:
    """Stores ground-plane homography or pixel-to-metre scale for automatic density calculation."""

    mode: str = "uncalibrated"                  # "homography" | "reference_scale" | "uncalibrated"
    image_points: list[tuple[float, float]] | None = None  # 4 normalized (0..1) vertices on ground plane
    width_m: float = 0.0
    height_m: float = 0.0
    ref_points: list[tuple[float, float]] | None = None    # 2 normalized (0..1) endpoints
    ref_distance_m: float = 0.0
    camera_source: str = ""

    @property
    def is_calibrated(self) -> bool:
        if self.mode == "homography":
            return bool(self.image_points and len(self.image_points) == 4 and self.width_m > 0 and self.height_m > 0)
        if self.mode == "reference_scale":
            return bool(self.ref_points and len(self.ref_points) == 2 and self.ref_distance_m > 0)
        return False

    def homography_matrix(self, frame_width: int, frame_height: int) -> np.ndarray | None:
        """Compute 3x3 image-pixel -> world-metres homography when mode == 'homography'."""
        if self.mode != "homography" or not self.is_calibrated:
            return None
        assert self.image_points is not None
        src = np.array(
            [(px * frame_width, py * frame_height) for px, py in self.image_points],
            dtype=np.float32,
        )
        dst = np.array(
            [(0.0, 0.0), (self.width_m, 0.0), (self.width_m, self.height_m), (0.0, self.height_m)],
            dtype=np.float32,
        )
        return cv2.getPerspectiveTransform(src, dst)

    def meters_per_pixel(self, frame_width: int, frame_height: int) -> float | None:
        """Return isotropic ground scale (m/px) when mode == 'reference_scale'."""
        if self.mode != "reference_scale" or not self.is_calibrated:
            return None
        assert self.ref_points is not None
        (x1, y1), (x2, y2) = self.ref_points
        px_dist = float(np.hypot((x2 - x1) * frame_width, (y2 - y1) * frame_height))
        if px_dist <= 1e-3:
            return None
        return float(self.ref_distance_m) / px_dist

    def polygon_area_sqm(
        self,
        poly: list[tuple[float, float]],
        frame_width: int,
        frame_height: int,
    ) -> float | None:
        """Project a normalized polygon to ground-plane metres and compute physical area (m^2)."""
        if len(poly) < 3 or frame_width <= 0 or frame_height <= 0:
            return None

        if self.mode == "homography":
            h_mat = self.homography_matrix(frame_width, frame_height)
            if h_mat is None:
                return None
            pts = np.array(
                [[[px * frame_width, py * frame_height] for px, py in poly]],
                dtype=np.float32,
            )
            world = cv2.perspectiveTransform(pts, h_mat)[0]
            return _shoelace_area(world)

        if self.mode == "reference_scale":
            mpp = self.meters_per_pixel(frame_width, frame_height)
            if mpp is None:
                return None
            world = np.array(
                [(px * frame_width * mpp, py * frame_height * mpp) for px, py in poly],
                dtype=np.float32,
            )
            return _shoelace_area(world)

        return None

    def speed_to_mps(
        self,
        p1_px: tuple[float, float],
        p2_px: tuple[float, float],
        dt_s: float,
        frame_width: int,
        frame_height: int,
    ) -> float | None:
        """Convert two image pixel feet coordinates over dt_s into physical speed (m/s)."""
        if dt_s <= 1e-6 or not self.is_calibrated:
            return None
        if self.mode == "homography":
            h_mat = self.homography_matrix(frame_width, frame_height)
            if h_mat is None:
                return None
            pts = np.array([[[p1_px[0], p1_px[1]], [p2_px[0], p2_px[1]]]], dtype=np.float32)
            world = cv2.perspectiveTransform(pts, h_mat)[0]
            dist_m = float(np.hypot(world[1][0] - world[0][0], world[1][1] - world[0][1]))
            return dist_m / dt_s
        if self.mode == "reference_scale":
            mpp = self.meters_per_pixel(frame_width, frame_height)
            if mpp is None:
                return None
            dist_px = float(np.hypot(p2_px[0] - p1_px[0], p2_px[1] - p1_px[1]))
            return (dist_px * mpp) / dt_s
        return None

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "is_calibrated": self.is_calibrated,
            "image_points": [[x, y] for x, y in self.image_points] if self.image_points else None,
            "width_m": self.width_m,
            "height_m": self.height_m,
            "ref_points": [[x, y] for x, y in self.ref_points] if self.ref_points else None,
            "ref_distance_m": self.ref_distance_m,
            "camera_source": self.camera_source,
        }


def _shoelace_area(pts: np.ndarray) -> float:
    x = pts[:, 0].astype(np.float64)
    y = pts[:, 1].astype(np.float64)
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def validate_calibration_payload(payload: dict) -> CalibrationProfile:
    """Validate incoming calibration payload and return CalibrationProfile."""
    mode = str(payload.get("mode", "uncalibrated")).strip().lower()
    src = str(payload.get("camera_source", ""))
    if mode == "uncalibrated":
        return CalibrationProfile(mode="uncalibrated", camera_source=src)

    if mode == "homography":
        raw_pts = payload.get("image_points") or []
        if len(raw_pts) != 4:
            raise ValueError("Homography calibration requires exactly 4 image points.")
        pts = []
        for p in raw_pts:
            x, y = float(p[0]), float(p[1])
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError("Calibration points must be normalized within 0..1.")
            pts.append((round(x, 4), round(y, 4)))
        wm = float(payload.get("width_m") or 0.0)
        hm = float(payload.get("height_m") or 0.0)
        if wm <= 0.2 or hm <= 0.2:
            raise ValueError("Real-world width and height in metres must both be > 0.2 m.")
        prof = CalibrationProfile(mode="homography", image_points=pts, width_m=wm, height_m=hm, camera_source=src)
        if prof.homography_matrix(1000, 1000) is None:
            raise ValueError("Degenerate calibration points.")
        return prof

    if mode == "reference_scale":
        raw_pts = payload.get("ref_points") or []
        if len(raw_pts) != 2:
            raise ValueError("Reference scale calibration requires exactly 2 image points.")
        pts = []
        for p in raw_pts:
            x, y = float(p[0]), float(p[1])
            if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
                raise ValueError("Reference points must be normalized within 0..1.")
            pts.append((round(x, 4), round(y, 4)))
        dist = float(payload.get("ref_distance_m") or 0.0)
        if dist <= 0.1:
            raise ValueError("Reference distance in metres must be > 0.1 m.")
        if np.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]) < 1e-3:
            raise ValueError("Reference points must be distinct.")
        return CalibrationProfile(mode="reference_scale", ref_points=pts, ref_distance_m=dist, camera_source=src)

    raise ValueError(f"Unsupported calibration mode: {mode!r}")


def load_calibration(path: str | Path) -> CalibrationProfile:
    p = Path(path)
    if not p.is_file():
        return CalibrationProfile()
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        return validate_calibration_payload(raw)
    except Exception:
        return CalibrationProfile()


def save_calibration(path: str | Path, profile: CalibrationProfile) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(profile.to_dict(), indent=2) + "\n", encoding="utf-8")
