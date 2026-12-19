"""Conservative crowd risk classification, abnormal movement separation, and alert gating."""
from collections import defaultdict, deque
from collections.abc import Sequence
import numpy as np
from .behaviour import BehaviourStats
from .detector import Track
from .flow import FlowStats
from .models import Risk
from .zones import ZoneMap

_RISK_ORDER: dict[Risk, int] = {
    Risk.NORMAL: 0,
    Risk.MODERATE: 1,
    Risk.HIGH: 2,
    Risk.CRITICAL: 3,
}
_ORDER_TO_RISK: tuple[Risk, ...] = (
    Risk.NORMAL,
    Risk.MODERATE,
    Risk.HIGH,
    Risk.CRITICAL,
)


class SpeedTracker:
    """Computes per-track speeds (px/s) and groups them by zone."""

    def __init__(self, max_age_s: float = 10.0) -> None:
        self._max_age_s = max_age_s
        self._prev: dict[int, tuple[float, float, float]] = {}

    def reset(self) -> None:
        """Clear previous track positions when looping a video."""
        self._prev.clear()

    def update(
        self,
        tracks: Sequence[Track],
        zmap: ZoneMap,
        width: int,
        height: int,
        now: float,
    ) -> dict[str, list[float]]:
        """Update track history and return a list of speeds for each zone."""
        zone_speeds: dict[str, list[float]] = {z: [] for z in zmap.zones}
        for t in tracks:
            if t.id in self._prev:
                px, py, pt = self._prev[t.id]
                dt = max(now - pt, 1e-3)
                speed = float(np.hypot(t.cx - px, t.cy - py) / dt)
                zone = zmap.locate(t.cx, t.cy, width, height)
                if zone is not None:
                    zone_speeds[zone].append(speed)
            self._prev[t.id] = (t.cx, t.cy, now)

        stale = [tid for tid, (_, _, pt) in self._prev.items() if now - pt > self._max_age_s]
        for tid in stale:
            del self._prev[tid]
        return zone_speeds


class RiskScorer:
    """Evaluates zone occupancy risk separately from optical-flow/track movement anomalies."""

    def __init__(
        self,
        zone_limit: int,
        zone_limits: dict[str, int] | None = None,
        history: int = 30,
        flow_high_mag: float = 60.0,
        flow_chaos_mag: float = 15.0,
        speed_run_thresh: float = 150.0,
        w_density: float = 0.60,
        w_rise: float = 0.25,
        w_flow_mag: float = 0.35,
        w_flow_entropy: float = 0.30,
        w_track_run: float = 0.25,
        w_track_dwell: float = 0.15,
        w_track_turn: float = 0.15,
        med_thresh: float = 0.5,
        high_thresh: float = 0.8,
        normal_max_pct: float = 35.0,
        low_max_pct: float = 55.0,
        medium_max_pct: float = 75.0,
        high_max_pct: float = 90.0,
        hysteresis_pct: float = 5.0,
        confirm_frames: int = 5,
        deescalate_frames: int = 4,
        abnormal_min_count: int = 5,
        abnormal_flow_thresh: float = 0.45,
    ) -> None:
        self.limit = max(1, int(zone_limit))
        self.zone_limits: dict[str, int] = (
            {k: max(1, int(v)) for k, v in zone_limits.items() if v is not None}
            if zone_limits
            else {}
        )
        self.flow_high_mag = max(1e-6, float(flow_high_mag))
        self.flow_chaos_mag = max(1e-6, float(flow_chaos_mag))
        self.speed_run_thresh = float(speed_run_thresh)
        self.w_density = float(w_density)
        self.w_rise = float(w_rise)
        self.w_flow_mag = float(w_flow_mag)
        self.w_flow_entropy = float(w_flow_entropy)
        self.w_track_run = float(w_track_run)
        self.w_track_dwell = float(w_track_dwell)
        self.w_track_turn = float(w_track_turn)
        self.med_thresh = float(med_thresh)
        self.high_thresh = float(high_thresh)

        self.normal_max_pct = float(normal_max_pct)
        self.low_max_pct = float(low_max_pct)
        self.medium_max_pct = float(medium_max_pct)
        self.high_max_pct = float(high_max_pct)
        self.hysteresis_pct = max(0.0, float(hysteresis_pct))
        self.confirm_frames = max(1, int(confirm_frames))
        self.deescalate_frames = max(1, int(deescalate_frames))
        self.abnormal_min_count = max(1, int(abnormal_min_count))
        self.abnormal_flow_thresh = max(0.1, float(abnormal_flow_thresh))

        self.count_hist: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=history))
        self.last_causes: dict[str, str] = {}
        self.last_occupancy_pct: dict[str, float] = {}
        self.last_abnormal: dict[str, bool] = {}
        self.last_abnormal_reason: dict[str, str] = {}

        self._level_state: dict[str, Risk] = {}
        self._pending_up: dict[str, tuple[Risk, int]] = {}
        self._pending_down: dict[str, tuple[Risk, int]] = {}
        self._abnormal_streak: dict[str, int] = defaultdict(int)

    def reset(self) -> None:
        """Reset transient hysteresis and confirmation history while preserving limits."""
        self.count_hist.clear()
        self.last_causes.clear()
        self.last_occupancy_pct.clear()
        self.last_abnormal.clear()
        self.last_abnormal_reason.clear()
        self._level_state.clear()
        self._pending_up.clear()
        self._pending_down.clear()
        self._abnormal_streak.clear()

    def set_limits(self, limits: dict[str, int | None]) -> None:
        """Update per-zone limits for hot-reloading zones."""
        self.zone_limits = {k: max(1, int(v)) for k, v in limits.items() if v is not None}

    def update_thresholds(
        self,
        normal_max_pct: float,
        low_max_pct: float,
        medium_max_pct: float,
        high_max_pct: float,
        hysteresis_pct: float,
        confirm_frames: int,
        deescalate_frames: int,
        abnormal_min_count: int,
    ) -> None:
        """Hot-update risk classification and hysteresis settings from runtime configuration."""
        self.normal_max_pct = float(normal_max_pct)
        self.low_max_pct = float(low_max_pct)
        self.medium_max_pct = float(medium_max_pct)
        self.high_max_pct = float(high_max_pct)
        self.hysteresis_pct = max(0.0, float(hysteresis_pct))
        self.confirm_frames = max(1, int(confirm_frames))
        self.deescalate_frames = max(1, int(deescalate_frames))
        self.abnormal_min_count = max(1, int(abnormal_min_count))

    def cause(self, zone: str) -> str:
        """Return the occupancy-based reason recorded on the last update for zone."""
        return self.last_causes.get(zone, "normal crowd presence")

    def occupancy_pct(self, zone: str) -> float:
        """Return last computed occupancy percentage for zone."""
        return self.last_occupancy_pct.get(zone, 0.0)

    def has_sustained_abnormal(self, zone: str) -> bool:
        """Return True when corroborating abnormal movement was sustained independently."""
        return self.last_abnormal.get(zone, False)

    def abnormal_reason(self, zone: str) -> str:
        """Return specific abnormal movement indicator string if active."""
        return self.last_abnormal_reason.get(zone, "normal movement")

    def _raw_level_from_occupancy(self, occ_pct: float, corroborated_motion: bool = False) -> Risk:
        if occ_pct >= self.high_max_pct:
            return Risk.CRITICAL
        if corroborated_motion and occ_pct >= max(self.medium_max_pct, self.high_max_pct - 5.0):
            return Risk.CRITICAL
        if occ_pct >= self.medium_max_pct:
            return Risk.HIGH
        if occ_pct >= self.low_max_pct:
            return Risk.MODERATE
        return Risk.NORMAL

    def _threshold_for_level(self, level: Risk) -> float:
        if level == Risk.CRITICAL:
            return self.high_max_pct
        if level == Risk.HIGH:
            return self.medium_max_pct
        if level == Risk.MODERATE:
            return self.low_max_pct
        return 0.0

    def _apply_hysteresis_and_confirm(
        self,
        zone: str,
        occ_pct: float,
        corroborated_motion: bool,
    ) -> Risk:
        raw_target = self._raw_level_from_occupancy(occ_pct, corroborated_motion=corroborated_motion)
        curr = self._level_state.get(zone, Risk.NORMAL)
        raw_idx = _RISK_ORDER[raw_target]
        curr_idx = _RISK_ORDER[curr]

        if raw_idx > curr_idx:
            self._pending_down.pop(zone, None)
            pend_lvl, streak = self._pending_up.get(zone, (raw_target, 0))
            streak = (streak + 1) if pend_lvl == raw_target else 1
            self._pending_up[zone] = (raw_target, streak)
            if streak >= self.confirm_frames:
                self._level_state[zone] = raw_target
                self._pending_up.pop(zone, None)
                return raw_target
            return curr

        if raw_idx < curr_idx:
            self._pending_up.pop(zone, None)
            curr_enter = self._threshold_for_level(curr)
            if occ_pct >= (curr_enter - self.hysteresis_pct):
                self._pending_down.pop(zone, None)
                return curr

            effective_target = raw_target
            for idx in range(curr_idx - 1, raw_idx, -1):
                lvl = _ORDER_TO_RISK[idx]
                if occ_pct >= (self._threshold_for_level(lvl) - self.hysteresis_pct):
                    effective_target = lvl
                    break

            pend_lvl, streak = self._pending_down.get(zone, (effective_target, 0))
            streak = (streak + 1) if pend_lvl == effective_target else 1
            self._pending_down[zone] = (effective_target, streak)
            if streak >= self.deescalate_frames:
                self._level_state[zone] = effective_target
                self._pending_down.pop(zone, None)
                return effective_target
            return curr

        self._pending_up.pop(zone, None)
        self._pending_down.pop(zone, None)
        return curr

    def update(
        self,
        zone: str,
        count: float,
        speeds: list[float] | None = None,
        flow: FlowStats | None = None,
        behaviour: BehaviourStats | None = None,
        capacity: float | None = None,
    ) -> tuple[float, Risk]:
        eff_cap = max(1.0, float(capacity)) if capacity is not None else float(
            max(1, int(self.zone_limits.get(zone, self.limit)))
        )
        self.count_hist[zone].append(float(count))
        occ_pct = (max(0.0, float(count)) / eff_cap) * 100.0
        self.last_occupancy_pct[zone] = round(occ_pct, 1)

        # Evaluate abnormal movement strictly as a separate cue (never solely from headcount)
        flow_mag_norm = min(flow.mean_mag / self.flow_high_mag, 1.0) if flow is not None else 0.0
        flow_run = max(flow_mag_norm, flow.stampede) if flow is not None else 0.0
        flow_chaos_gate = min(flow.mean_mag / self.flow_chaos_mag, 1.0) if flow is not None else 0.0
        flow_ent = (flow.entropy * flow_chaos_gate) if flow is not None else 0.0

        track_run = float(np.mean([s > self.speed_run_thresh for s in speeds])) if speeds else 0.0
        has_mature = behaviour is not None and behaviour.mature_tracks > 0
        track_turn = behaviour.turn_ratio if has_mature else 0.0

        fast_motion_score = max(flow_run, track_run)
        chaos_motion_score = max(flow_ent, track_turn)
        corroborated_fast = (flow is not None and flow_run >= self.abnormal_flow_thresh) and (
            track_run >= 0.25 or flow_run >= 0.65
        )
        # Calm two-way pedestrian walking can have high angle entropy; require track sharp turns when mature
        # tracks are available, or genuinely high chaotic flow energy otherwise.
        if has_mature:
            corroborated_chaos = (flow_ent >= 0.65 and track_turn >= 0.20) or track_turn >= 0.40
        else:
            corroborated_chaos = flow_ent >= max(self.abnormal_flow_thresh, 0.70)

        if count >= self.abnormal_min_count and (corroborated_fast or corroborated_chaos):
            self._abnormal_streak[zone] += 1
        else:
            self._abnormal_streak[zone] = 0

        sustained_abnormal = self._abnormal_streak[zone] >= self.confirm_frames
        self.last_abnormal[zone] = sustained_abnormal

        if sustained_abnormal:
            if corroborated_fast and fast_motion_score >= chaos_motion_score:
                self.last_abnormal_reason[zone] = "rapid directional movement detected"
            else:
                self.last_abnormal_reason[zone] = "erratic or chaotic movement detected"
        else:
            self.last_abnormal_reason[zone] = "normal movement"

        # Occupancy risk classification remains realistic and conservative
        level = self._apply_hysteresis_and_confirm(
            zone,
            occ_pct,
            corroborated_motion=sustained_abnormal,
        )

        if level == Risk.CRITICAL:
            reason = f"critical crowd concentration ({occ_pct:.1f}% occupancy)"
        elif level == Risk.HIGH:
            reason = f"significant crowd concentration ({occ_pct:.1f}% occupancy)"
        elif level == Risk.MODERATE:
            reason = f"moderate crowd concentration ({occ_pct:.1f}% occupancy)"
        else:
            reason = f"ordinary presence ({occ_pct:.1f}% occupancy)"
        self.last_causes[zone] = reason

        score = min(1.5, occ_pct / 100.0)
        return round(score, 3), level


class ConditionAlertGate:
    """Fires confirmed alerts on MEDIUM/HIGH/CRITICAL conditions without repeating identical state."""

    def __init__(self, cooldown_s: float = 30.0) -> None:
        self.cooldown_s = max(0.0, float(cooldown_s))
        self._active_level: dict[tuple[str, str], Risk] = {}
        self._last_alert_ts: dict[tuple[str, str], float] = {}

    def reset(self) -> None:
        self._active_level.clear()
        self._last_alert_ts.clear()

    def should_emit(
        self,
        zone: str,
        kind: str,
        level: Risk,
        now: float,
    ) -> bool:
        """Emit only when severity >= MEDIUM and condition is new or escalated."""
        key = (zone, kind)
        if _RISK_ORDER[level] < _RISK_ORDER[Risk.MODERATE]:
            self._active_level.pop(key, None)
            return False

        prev_lvl = self._active_level.get(key)
        if prev_lvl is None:
            if key in self._last_alert_ts and (now - self._last_alert_ts[key]) < self.cooldown_s:
                return False
            self._active_level[key] = level
            self._last_alert_ts[key] = now
            return True

        if _RISK_ORDER[level] > _RISK_ORDER[prev_lvl]:
            self._active_level[key] = level
            self._last_alert_ts[key] = now
            return True

        if _RISK_ORDER[level] < _RISK_ORDER[prev_lvl]:
            self._active_level[key] = level

        return False


class SustainedOvercrowdingGate:
    """Triggers overcrowding only after a zone stays above limit for hold_s consecutive seconds without repeat spam."""

    def __init__(self, hold_s: float = 3.0, cooldown_s: float = 30.0) -> None:
        self.hold_s = max(0.0, float(hold_s))
        self.cooldown_s = max(0.0, float(cooldown_s))
        self._above_since: dict[str, float] = {}
        self._last_alert: dict[str, float] = {}
        self._active: dict[str, bool] = {}

    def reset(self) -> None:
        self._above_since.clear()
        self._last_alert.clear()
        self._active.clear()

    def check(self, zone: str, count: float, limit: int, now: float) -> bool:
        """Return True when zone stays above limit for >= hold_s; suppresses repeat alerts until condition clears."""
        if count <= limit:
            self._above_since.pop(zone, None)
            self._active.pop(zone, None)
            return False
        start = self._above_since.setdefault(zone, now)
        if (now - start) < self.hold_s:
            return False
        if self._active.get(zone, False):
            return False
        last = self._last_alert.get(zone, -1e18)
        if (now - last) <= self.cooldown_s:
            return False
        self._last_alert[zone] = now
        self._active[zone] = True
        return True
