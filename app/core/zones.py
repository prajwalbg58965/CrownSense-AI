"""Zone geometry, validation, JSON persistence, and point-in-zone assignment."""
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import cv2
import numpy as np


@dataclass(frozen=True)
class ZoneSpec:
    name: str
    polygon: list[tuple[float, float]]
    limit: int | None = None
    area_sqm: float | None = None


def validate_zone_spec(
    name: str,
    polygon: Sequence[Sequence[float]],
    limit: int | None = None,
    existing_names: Iterable[str] | None = None,
) -> ZoneSpec:
    """Validate zone fields and return a normalized ZoneSpec, raising ValueError on bad input."""
    clean_name = str(name).strip()
    if not clean_name:
        raise ValueError("Zone name must not be empty.")
    if existing_names is not None and clean_name in set(existing_names):
        raise ValueError(f"Zone '{clean_name}' already exists.")
    if len(polygon) < 3:
        raise ValueError("Zone polygon must have at least 3 points.")

    pts: list[tuple[float, float]] = []
    for pt in polygon:
        if len(pt) != 2:
            raise ValueError("Each polygon point must have 2 coordinates (x, y).")
        x, y = float(pt[0]), float(pt[1])
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            raise ValueError("Polygon coordinates must be within 0..1.")
        pts.append((x, y))

    clean_limit: int | None = None
    if limit is not None:
        if int(limit) < 1:
            raise ValueError("Zone limit must be >= 1.")
        clean_limit = int(limit)

    return ZoneSpec(name=clean_name, polygon=pts, limit=clean_limit)


def load_zones(
    zones_path: str | Path,
    fallback_zones: dict[str, list[tuple[float, float]]],
    default_limit: int | None = None,
) -> dict[str, ZoneSpec]:
    """Load zones from JSON file if present, otherwise build defaults from config."""
    path = Path(zones_path)
    if path.is_file():
        raw = json.loads(path.read_text(encoding="utf-8"))
        out: dict[str, ZoneSpec] = {}
        for item in raw:
            raw_lim = item.get("capacity", item.get("limit"))
            spec = validate_zone_spec(
                item["name"],
                item["polygon"],
                raw_lim,
                existing_names=out.keys(),
            )
            area_sqm = item.get("area_sqm")
            if area_sqm is not None:
                spec = ZoneSpec(
                    name=spec.name,
                    polygon=spec.polygon,
                    limit=spec.limit,
                    area_sqm=float(area_sqm),
                )
            out[spec.name] = spec
        return out

    return {
        name: validate_zone_spec(name, poly, default_limit)
        for name, poly in fallback_zones.items()
    }


def save_zones(zones_path: str | Path, zones: dict[str, ZoneSpec]) -> None:
    """Persist zones dictionary to JSON file."""
    path = Path(zones_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = []
    for spec in zones.values():
        row: dict = {
            "name": spec.name,
            "polygon": [[round(x, 4), round(y, 4)] for x, y in spec.polygon],
            "limit": int(spec.limit) if spec.limit is not None else None,
        }
        if spec.area_sqm is not None:
            row["area_sqm"] = float(spec.area_sqm)
        payload.append(row)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def effective_zone_capacity(
    explicit_capacity: float | int | None,
    area_px: int,
    area_sqm: float | None = None,
    people_per_100k_px: float = 15.0,
    people_per_sqm: float = 2.0,
) -> tuple[float, str]:
    """Return (capacity_people, source) using actual capacity or a documented density estimate."""
    if explicit_capacity is not None and float(explicit_capacity) > 0:
        return float(explicit_capacity), "zone_capacity"
    if area_sqm is not None and float(area_sqm) > 0:
        return max(1.0, float(area_sqm) * float(people_per_sqm)), "area_sqm_estimate"
    if area_px > 0:
        return max(1.0, (float(area_px) / 100_000.0) * float(people_per_100k_px)), "density_estimate"
    return 1.0, "default_fallback"


def zone_density_metrics(
    count: float,
    area_px: int,
    high_density_per_1k: float = 0.20,
    area_sqm: float | None = None,
) -> tuple[float, float]:
    """Return (people_per_1000_px, normalized_0_to_1) for a zone."""
    if area_px <= 0:
        return 0.0, 0.0
    per_1k = (float(count) / float(area_px)) * 1000.0
    norm = min(max(per_1k / max(float(high_density_per_1k), 1e-6), 0.0), 1.0)
    return per_1k, norm


def zone_density_display(
    count: float,
    area_px: int,
    area_sqm: float | None = None,
) -> dict:
    """Return separated physical (people/m^2) or documented image-space density without mislabeling."""
    c = max(0.0, float(count))
    if area_sqm is not None and float(area_sqm) > 0:
        val = c / float(area_sqm)
        return {
            "density_value": round(val, 3),
            "density_unit": "people/m2",
            "density_is_physical": True,
        }
    if area_px > 0:
        per_100k = (c / float(area_px)) * 100_000.0
        return {
            "density_value": round(per_100k, 2),
            "density_unit": "people/100k px (est.)",
            "density_is_physical": False,
        }
    return {
        "density_value": 0.0,
        "density_unit": "people/100k px (est.)",
        "density_is_physical": False,
    }


class ZoneMap:
    """Assigns points to named polygon zones (relative coords) and tracks optional limits."""

    def __init__(
        self,
        zones: dict[str, list[tuple[float, float]]] | dict[str, ZoneSpec],
        default_limit: int | None = None,
    ) -> None:
        self.polygons: dict[str, list[tuple[float, float]]] = {}
        self.limits: dict[str, int | None] = {}
        self.areas_sqm: dict[str, float | None] = {}
        self.zones: dict[str, np.ndarray] = {}
        self._mask_shape: tuple[int, int] | None = None
        self._masks: dict[str, np.ndarray] = {}
        self._areas: dict[str, int] = {}
        for name, item in zones.items():
            if isinstance(item, ZoneSpec):
                poly = item.polygon
                lim = item.limit
                sqm = item.area_sqm
            else:
                poly = list(item)
                lim = default_limit
                sqm = None
            self.polygons[name] = poly
            self.limits[name] = int(lim) if lim is not None else None
            self.areas_sqm[name] = sqm
            self.zones[name] = np.array(poly, dtype=np.float32)

    def masks(self, height: int, width: int) -> dict[str, np.ndarray]:
        """Return cached boolean polygon masks for frame size (height, width)."""
        if self._mask_shape != (height, width):
            self._mask_shape = (height, width)
            self._masks = {}
            self._areas = {}
            for name, poly in self.polygons.items():
                mask = np.zeros((height, width), dtype=np.uint8)
                pts = np.array(
                    [(int(round(px * width)), int(round(py * height))) for px, py in poly],
                    dtype=np.int32,
                )
                if len(pts) >= 3:
                    cv2.fillPoly(mask, [pts], 1)
                bool_mask = mask.astype(bool)
                self._masks[name] = bool_mask
                self._areas[name] = int(bool_mask.sum())
        return self._masks

    def areas(self, height: int, width: int) -> dict[str, int]:
        """Return pixel area of each zone polygon for frame size (height, width)."""
        self.masks(height, width)
        return dict(self._areas)

    def limit_for(self, zone: str, fallback: int | None = None) -> int | None:
        return self.limits.get(zone, fallback)

    def locate(self, x: float, y: float, w: int, h: int) -> str | None:
        pt = (x / w, y / h)
        for name, poly in self.zones.items():
            if cv2.pointPolygonTest(poly, pt, False) >= 0:
                return name
        return None

    def count(self, points: list[tuple[float, float]], w: int, h: int) -> dict[str, int]:
        counts = {n: 0 for n in self.zones}
        for x, y in points:
            z = self.locate(x, y, w, h)
            if z:
                counts[z] += 1
        return counts

    def count_tracks(self, tracks: Sequence, w: int, h: int) -> dict[str, int]:
        """Count unique track IDs strictly inside their respective zone boundaries."""
        counts = {n: 0 for n in self.zones}
        seen_ids: set[int] = set()
        for t in tracks:
            tid = int(t.id)
            if tid in seen_ids:
                continue
            seen_ids.add(tid)
            z = self.locate(t.cx, t.cy, w, h)
            if z is not None:
                counts[z] += 1
        return counts


class ZoneCrossingCounter:
    """Tracks cumulative in/out zone border crossings using persistent track IDs."""

    def __init__(self, zone_names: Iterable[str], stale_frames: int = 60) -> None:
        self._stale_frames = max(1, int(stale_frames))
        self._frame_idx = 0
        self._prev_zone: dict[int, str | None] = {}
        self._last_seen: dict[int, int] = {}
        self.in_counts: dict[str, int] = {z: 0 for z in zone_names}
        self.out_counts: dict[str, int] = {z: 0 for z in zone_names}

    def reset(self) -> None:
        """Reset crossing counters and previous track zone memberships."""
        self._frame_idx = 0
        self._prev_zone.clear()
        self._last_seen.clear()
        for z in self.in_counts:
            self.in_counts[z] = 0
            self.out_counts[z] = 0

    def sync_zones(self, zone_names: Iterable[str]) -> None:
        names = set(zone_names)
        for z in names:
            self.in_counts.setdefault(z, 0)
            self.out_counts.setdefault(z, 0)
        for z in list(self.in_counts):
            if z not in names:
                del self.in_counts[z]
                del self.out_counts[z]
        for tid, prev in list(self._prev_zone.items()):
            if prev is not None and prev not in names:
                self._prev_zone[tid] = None

    def update(
        self,
        tracks: Sequence,
        zone_map: ZoneMap,
        width: int,
        height: int,
    ) -> dict[str, tuple[int, int]]:
        """Update crossings from track positions and return {zone: (in_count, out_count)}."""
        self._frame_idx += 1
        self.sync_zones(zone_map.zones.keys())

        for t in tracks:
            curr = zone_map.locate(t.cx, t.cy, width, height)
            if t.id in self._prev_zone:
                prev = self._prev_zone[t.id]
                if prev != curr:
                    if prev is not None and prev in self.out_counts:
                        self.out_counts[prev] += 1
                    if curr is not None and curr in self.in_counts:
                        self.in_counts[curr] += 1
            self._prev_zone[t.id] = curr
            self._last_seen[t.id] = self._frame_idx

        stale = [
            tid for tid, seen in self._last_seen.items() if self._frame_idx - seen > self._stale_frames
        ]
        for tid in stale:
            del self._last_seen[tid]
            self._prev_zone.pop(tid, None)

        return {z: (self.in_counts[z], self.out_counts[z]) for z in zone_map.zones}

