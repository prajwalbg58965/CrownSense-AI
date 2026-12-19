"""Frame annotation helpers: zone polygons, track boxes/IDs, and zone counts."""
from collections.abc import Sequence
import cv2
import numpy as np
from app.core.detector import Track

_RISK_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "normal": (60, 175, 70),      # Green: Normal
    "moderate": (0, 200, 240),    # Yellow: Moderate
    "low": (0, 200, 240),
    "medium": (0, 165, 245),
    "high": (0, 130, 245),        # Orange: High
    "critical": (45, 55, 225),    # Red: Critical
}
_DEFAULT_ZONE_COLOR = (220, 180, 60)
_TRACK_COLOR = (255, 210, 60)
_STATE_COLORS_BGR: dict[str, tuple[int, int, int]] = {
    "new": (80, 220, 100),
    "matched": _TRACK_COLOR,
    "coasting": (0, 179, 255),
}
_FEET_COLOR = (0, 255, 180)
_FLOW_ARROW_COLOR = (0, 230, 255)


def _polygon_pixels(poly: Sequence[tuple[float, float]], width: int, height: int) -> np.ndarray:
    pts = [(int(round(px * width)), int(round(py * height))) for px, py in poly]
    return np.array(pts, dtype=np.int32).reshape((-1, 1, 2))


def _draw_label(frame: np.ndarray, text: str, x: int, y: int, bg_color: tuple[int, int, int]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thickness = 0.55, 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    h, w = frame.shape[:2]
    tx = max(4, min(x, max(4, w - tw - 10)))
    ty = max(th + 8, min(y, max(th + 8, h - baseline - 4)))
    cv2.rectangle(frame, (tx - 4, ty - th - 6), (tx + tw + 4, ty + baseline + 2), (20, 24, 30), -1)
    cv2.rectangle(frame, (tx - 4, ty - th - 6), (tx + tw + 4, ty + baseline + 2), bg_color, 1)
    cv2.putText(frame, text, (tx, ty), font, scale, (240, 245, 250), thickness, cv2.LINE_AA)


def draw_zones(
    frame: np.ndarray,
    zones: dict[str, list[tuple[float, float]]],
    counts: dict[str, int | float],
    risks: dict[str, str] | None = None,
) -> np.ndarray:
    """Return a copy of frame with zone polygons and per-zone counts drawn."""
    out = frame.copy()
    h, w = out.shape[:2]
    for name, poly in zones.items():
        if len(poly) < 3:
            continue
        pts = _polygon_pixels(poly, w, h)
        risk = risks.get(name) if risks else None
        color = _RISK_COLORS_BGR.get(risk or "", _DEFAULT_ZONE_COLOR)
        cv2.polylines(out, [pts], isClosed=True, color=color, thickness=2)
        min_x = int(pts[:, 0, 0].min())
        min_y = int(pts[:, 0, 1].min())
        val = counts.get(name, 0)
        count_txt = f"{int(val)}" if isinstance(val, int) or float(val).is_integer() else f"{val:.1f}"
        label = f"Zone {name}: {count_txt}"
        if risk:
            label = f"{label} ({risk})"
        _draw_label(out, label, min_x + 8, min_y + 26, color)
    return out


def draw_tracks(
    frame: np.ndarray,
    tracks: Sequence[Track],
    max_box_age_ms: float = 700.0,
    debug: bool = False,
    show_ids: bool = True,
    show_conf: bool = False,
) -> np.ndarray:
    """Return a copy of frame with track bounding boxes (faded by age), optional IDs/conf, and feet points."""
    out = frame.copy()
    h, w = out.shape[:2]
    denom = max(float(max_box_age_ms), 1.0)
    for t in tracks:
        x1, y1, x2, y2 = t.box
        x1 = max(0, min(w - 1, x1))
        x2 = max(0, min(w - 1, x2))
        y1 = max(0, min(h - 1, y1))
        y2 = max(0, min(h - 1, y2))
        cx = max(0, min(w - 1, int(round(t.cx))))
        cy = max(0, min(h - 1, int(round(t.cy))))

        age_ratio = float(np.clip(t.age_ms / denom, 0.0, 1.0))
        alpha = max(0.25, 1.0 - 0.75 * age_ratio)
        thickness = 2 if age_ratio < 0.35 else 1
        color = _STATE_COLORS_BGR.get(t.state, _TRACK_COLOR) if debug else _TRACK_COLOR
        if debug:
            label = f"ID {t.id} {t.conf:.2f} [{t.state}] {int(round(t.age_ms))}ms"
        else:
            parts: list[str] = []
            if show_ids:
                parts.append(f"ID {t.id}")
            if show_conf:
                parts.append(f"{t.conf:.2f}")
            label = " ".join(parts)

        if alpha >= 0.99:
            cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
            cv2.circle(out, (cx, cy), 4, _FEET_COLOR, -1)
            if label:
                _draw_label(out, label, x1, y1 - 4, color)
        else:
            rx1 = max(0, x1 - 4)
            ry1 = max(0, y1 - 28)
            rx2 = min(w, max(x2 + 4, x1 + max(len(label), 2) * 11 + 12))
            ry2 = min(h, max(y2, cy) + 6)
            if rx2 > rx1 and ry2 > ry1:
                roi = out[ry1:ry2, rx1:rx2]
                layer = roi.copy()
                cv2.rectangle(layer, (x1 - rx1, y1 - ry1), (x2 - rx1, y2 - ry1), color, thickness)
                cv2.circle(layer, (cx - rx1, cy - ry1), 4, _FEET_COLOR, -1)
                if label:
                    _draw_label(layer, label, x1 - rx1, y1 - 4 - ry1, color)
                cv2.addWeighted(layer, alpha, roi, 1.0 - alpha, 0.0, dst=roi)
    return out


def draw_flow_arrows(
    frame: np.ndarray,
    zones: dict[str, list[tuple[float, float]]],
    flow_vectors: dict[str, tuple[float, float]],
    min_mag: float = 3.0,
) -> np.ndarray:
    """Draw a flow direction arrow inside each zone with non-trivial motion."""
    out = frame.copy()
    h, w = out.shape[:2]
    for name, poly in zones.items():
        if len(poly) < 3 or name not in flow_vectors:
            continue
        dx, dy = flow_vectors[name]
        mag = float(np.hypot(dx, dy))
        if mag < min_mag:
            continue
        pts = _polygon_pixels(poly, w, h)
        cx = int(pts[:, 0, 0].mean())
        cy = int(pts[:, 0, 1].mean())
        length = min(64.0, max(18.0, mag * 0.8))
        tx = int(round(np.clip(cx + (dx / mag) * length, 4, w - 5)))
        ty = int(round(np.clip(cy + (dy / mag) * length, 4, h - 5)))
        cv2.arrowedLine(out, (cx, cy), (tx, ty), _FLOW_ARROW_COLOR, 2, cv2.LINE_AA, tipLength=0.32)
    return out


def draw_raw_detections(
    frame: np.ndarray,
    boxes: Sequence[Sequence[float]],
    scores: Sequence[float] | None = None,
) -> np.ndarray:
    """Draw raw unfiltered detections and confidence scores for diagnostics overlay."""
    out = frame.copy()
    h, w = out.shape[:2]
    raw_color = (230, 140, 255)  # Magenta-violet distinct from confirmed tracks
    for idx, b in enumerate(boxes):
        x1, y1, x2, y2 = [int(round(v)) for v in b[:4]]
        x1, x2 = max(0, min(w - 1, x1)), max(0, min(w - 1, x2))
        y1, y2 = max(0, min(h - 1, y1)), max(0, min(h - 1, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        cv2.rectangle(out, (x1, y1), (x2, y2), raw_color, 1)
        if scores is not None and idx < len(scores):
            cv2.putText(
                out,
                f"{float(scores[idx]):.2f}",
                (x1, min(h - 4, y2 + 11)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                raw_color,
                1,
                cv2.LINE_AA,
            )
    return out


def annotate_frame(
    frame: np.ndarray,
    zones: dict[str, list[tuple[float, float]]],
    counts: dict[str, int | float],
    tracks: Sequence[Track],
    risks: dict[str, str] | None = None,
    flow_vectors: dict[str, tuple[float, float]] | None = None,
    max_box_age_ms: float = 700.0,
    debug: bool = False,
    show_ids: bool = True,
    show_conf: bool = False,
    raw_boxes: Sequence[Sequence[float]] | None = None,
    raw_scores: Sequence[float] | None = None,
) -> np.ndarray:
    """Return a copy of frame with zones, counts, optional flow arrows, raw boxes, and tracks drawn."""
    out = draw_zones(frame, zones, counts, risks=risks)
    if flow_vectors:
        out = draw_flow_arrows(out, zones, flow_vectors)
    if debug and raw_boxes:
        out = draw_raw_detections(out, raw_boxes, raw_scores)
    return draw_tracks(out, tracks, max_box_age_ms=max_box_age_ms, debug=debug, show_ids=show_ids, show_conf=show_conf)
