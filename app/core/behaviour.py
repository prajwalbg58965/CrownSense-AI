"""Track-based dwell time and direction change gated by minimum track age."""
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
import numpy as np
from .detector import Track
from .zones import ZoneMap


@dataclass(frozen=True)
class BehaviourStats:
    dwell_ratio: float = 0.0
    turn_ratio: float = 0.0
    loitering_count: int = 0
    erratic_count: int = 0
    mature_tracks: int = 0


@dataclass
class _TrackHistory:
    positions: deque[tuple[float, float]]
    age_frames: int = 0
    last_seen: int = 0


class BehaviourAnalyzer:
    """Computes dwell/loitering and sharp direction changes for mature tracks only."""

    def __init__(
        self,
        min_age_frames: int = 30,
        dwell_disp_px: float = 25.0,
        turn_angle_rad: float = np.pi / 2,
        min_step_px: float = 8.0,
        turn_stride: int = 5,
        stale_frames: int = 30,
    ) -> None:
        self.min_age_frames = max(1, int(min_age_frames))
        self.dwell_disp_px = float(dwell_disp_px)
        self.turn_angle_rad = float(turn_angle_rad)
        self.min_step_px = float(min_step_px)
        self.turn_stride = max(1, int(turn_stride))
        self.stale_frames = max(1, int(stale_frames))
        self._history_len = max(self.min_age_frames, 2 * self.turn_stride + 1)
        self._tracks: dict[int, _TrackHistory] = {}
        self._frame_idx = 0

    def reset(self) -> None:
        """Clear per-track age and trajectory state when looping a video."""
        self._tracks.clear()
        self._frame_idx = 0

    def _is_dwelling(self, positions: deque[tuple[float, float]]) -> bool:
        x0, y0 = positions[0]
        x1, y1 = positions[-1]
        return float(np.hypot(x1 - x0, y1 - y0)) <= self.dwell_disp_px

    def _is_sharp_turn(self, positions: deque[tuple[float, float]]) -> bool:
        k = self.turn_stride
        if len(positions) < 2 * k + 1:
            return False
        p0 = np.array(positions[-1 - 2 * k], dtype=np.float32)
        p1 = np.array(positions[-1 - k], dtype=np.float32)
        p2 = np.array(positions[-1], dtype=np.float32)
        v1 = p1 - p0
        v2 = p2 - p1
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < self.min_step_px or n2 < self.min_step_px:
            return False
        cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        return float(np.arccos(cos_a)) >= self.turn_angle_rad

    def update(
        self,
        tracks: Sequence[Track],
        zmap: ZoneMap,
        width: int,
        height: int,
    ) -> dict[str, BehaviourStats]:
        """Update track histories and return per-zone behaviour metrics."""
        self._frame_idx += 1
        zone_mature: dict[str, int] = {z: 0 for z in zmap.zones}
        zone_loiter: dict[str, int] = {z: 0 for z in zmap.zones}
        zone_erratic: dict[str, int] = {z: 0 for z in zmap.zones}

        for t in tracks:
            hist = self._tracks.get(t.id)
            if hist is None:
                hist = _TrackHistory(positions=deque(maxlen=self._history_len))
                self._tracks[t.id] = hist
            hist.positions.append((t.cx, t.cy))
            hist.age_frames += 1
            hist.last_seen = self._frame_idx

            if hist.age_frames < self.min_age_frames:
                continue

            zone = zmap.locate(t.cx, t.cy, width, height)
            if zone is None:
                continue

            zone_mature[zone] += 1
            if self._is_dwelling(hist.positions):
                zone_loiter[zone] += 1
            if self._is_sharp_turn(hist.positions):
                zone_erratic[zone] += 1

        stale = [
            tid for tid, h in self._tracks.items() if self._frame_idx - h.last_seen > self.stale_frames
        ]
        for tid in stale:
            del self._tracks[tid]

        out: dict[str, BehaviourStats] = {}
        for z in zmap.zones:
            m = zone_mature[z]
            out[z] = BehaviourStats(
                dwell_ratio=(zone_loiter[z] / m) if m > 0 else 0.0,
                turn_ratio=(zone_erratic[z] / m) if m > 0 else 0.0,
                loitering_count=zone_loiter[z],
                erratic_count=zone_erratic[z],
                mature_tracks=m,
            )
        return out
