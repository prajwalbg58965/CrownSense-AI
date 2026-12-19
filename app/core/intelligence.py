"""Automatic multi-signal crowd intelligence, local clustering, baseline learning, and alerts."""
from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass
import math
import time
import numpy as np
from .behaviour import BehaviourStats
from .detector import Track
from .flow import FlowStats
from .models import Alert, Risk
from .storage import ZoneBaselineRecord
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


def compute_local_concentration(
    tracks: Sequence[Track],
    zmap: ZoneMap,
    width: int,
    height: int,
) -> dict[str, float]:
    """Compute 0..1 spatial clustering/concentration per zone from track footprint & spacing."""
    zone_tracks: dict[str, list[Track]] = {z: [] for z in zmap.zones}
    for t in tracks:
        z = zmap.locate(t.cx, t.cy, width, height)
        if z is not None:
            zone_tracks[z].append(t)

    out: dict[str, float] = {}
    for z, items in zone_tracks.items():
        n = len(items)
        if n < 2:
            out[z] = 0.0
            continue
        heights = [max(10.0, float(t.box[3] - t.box[1])) for t in items]
        med_h = float(np.median(heights))
        # Characteristic personal spacing diameter (~0.85 * person height in image perspective)
        close_radius = max(12.0, med_h * 0.85)
        pts = np.array([(t.cx, t.cy) for t in items], dtype=np.float32)
        diff = pts[:, None, :] - pts[None, :, :]
        dist = np.hypot(diff[..., 0], diff[..., 1])
        np.fill_diagonal(dist, np.inf)
        min_dists = dist.min(axis=1)
        # Fraction of tracks with a close neighbor within crowding radius
        close_ratio = float(np.mean(min_dists <= close_radius))
        tightness = float(np.clip(1.0 - (np.median(min_dists) / (close_radius * 2.2)), 0.0, 1.0))
        out[z] = round(float(np.clip(0.55 * close_ratio + 0.45 * tightness, 0.0, 1.0)), 3)
    return out


def compute_relative_concentration(
    tracks: Sequence[Track],
    zone_tracks: Sequence[Track],
    zone_area_px: int,
    min_box_h: float = 20.0,
) -> float:
    """Compute 0..1 uncalibrated relative concentration from scale-aware personal footprint coverage."""
    n = len(zone_tracks)
    if n == 0 or zone_area_px <= 0:
        return 0.0

    # Estimate each person's projected personal-space footprint from observed bounding box height
    # (scales naturally with camera distance/perspective: smaller distant boxes -> higher capacity)
    all_h = [max(min_box_h, float(t.box[3] - t.box[1])) for t in (zone_tracks or tracks)]
    med_h = float(np.median(all_h)) if all_h else 100.0
    # Typical crowded person footprint (~2.2x bounding area including minimal standing buffer)
    person_footprint_px = max(400.0, (med_h * 0.42) * (med_h * 0.42) * 2.6)
    max_natural_people = max(4.0, float(zone_area_px) / person_footprint_px)
    return float(np.clip(n / max_natural_people, 0.0, 1.5))


class BaselineLearner:
    """Learns per-zone population/speed baselines over time without overriding safety ceilings."""

    def __init__(self, alpha: float = 0.02, min_samples: int = 20) -> None:
        self.alpha = float(alpha)
        self.min_samples = max(5, int(min_samples))
        self.records: dict[str, ZoneBaselineRecord] = {}

    def load(self, records: dict[str, ZoneBaselineRecord]) -> None:
        self.records = dict(records)

    def reset(self) -> None:
        # Keep learned historical baseline across video loops cleanly; only reset nothing destructive
        pass

    def update(
        self,
        zone: str,
        source: str,
        count: float,
        speed: float,
        now: float,
    ) -> tuple[bool, str, float]:
        """Update running baseline and return (is_unusual_accumulation, detail, speed_slowdown_ratio)."""
        rec = self.records.get(zone)
        if rec is None or rec.source != source:
            rec = ZoneBaselineRecord(
                zone=zone,
                source=source,
                samples=1,
                pop_ema=float(count),
                pop_var=1.0,
                speed_ema=max(0.0, float(speed)),
                hourly_peaks={},
                updated_ts=now,
            )
            self.records[zone] = rec
            return False, "learning baseline", 0.0

        a = self.alpha if rec.samples >= self.min_samples else (1.0 / (rec.samples + 1))
        diff = float(count) - rec.pop_ema
        pop_std = math.sqrt(max(rec.pop_var, 1.0))

        # Check unusual accumulation strictly against historical statistics before updating EMA
        is_unusual = (
            rec.samples >= self.min_samples
            and count >= 6.0
            and diff > max(4.0, 2.2 * pop_std)
        )
        detail = (
            f"+{diff:.1f} above baseline ({rec.pop_ema:.1f})"
            if is_unusual
            else "within normal historical range"
        )

        # Speed restriction check relative to typical learned zone flow speed
        slowdown_ratio = 0.0
        if rec.samples >= self.min_samples and rec.speed_ema > 8.0 and count >= 5.0:
            slowdown_ratio = float(np.clip((rec.speed_ema - speed) / rec.speed_ema, 0.0, 1.0))

        rec.samples += 1
        rec.pop_ema = (1.0 - a) * rec.pop_ema + a * float(count)
        rec.pop_var = (1.0 - a) * rec.pop_var + a * (diff * diff)
        if speed > 1.0 or rec.speed_ema > 0.0:
            rec.speed_ema = (1.0 - a) * rec.speed_ema + a * float(speed)
        hour_key = str(time.localtime(now).tm_hour)
        peaks = rec.hourly_peaks if rec.hourly_peaks is not None else {}
        peaks[hour_key] = max(float(peaks.get(hour_key, 0.0)), float(count))
        rec.hourly_peaks = peaks
        rec.updated_ts = now

        return is_unusual, detail, round(slowdown_ratio, 3)


@dataclass
class ZoneAssessment:
    risk: Risk
    severity_score: float
    density_sqm: float | None
    relative_concentration: float
    local_concentration: float
    avg_speed: float
    speed_unit: str
    density_slope: float
    congestion_duration_s: float
    mean_confidence: float
    reason: str
    supporting_metrics: dict
    auto_alerts: list[Alert]


def _piecewise_normalize(val: float, mod_t: float, high_t: float, crit_t: float) -> float:
    """Map metric onto normalized severity scale (MODERATE=0.45, HIGH=0.72, CRITICAL=1.0)."""
    if val <= 0.0:
        return 0.0
    if val < mod_t:
        return 0.45 * (val / max(mod_t, 1e-6))
    if val < high_t:
        return 0.45 + 0.27 * ((val - mod_t) / max(high_t - mod_t, 1e-6))
    if val < crit_t:
        return 0.72 + 0.28 * ((val - high_t) / max(crit_t - high_t, 1e-6))
    return min(1.5, 1.0 + 0.25 * ((val - crit_t) / max(crit_t, 1e-6)))


class CrowdIntelligenceEngine:
    """Automatic 6-signal crowd analysis with temporal smoothing, hysteresis, and safety floors."""

    def __init__(
        self,
        moderate_sqm: float = 0.50,
        high_sqm: float = 1.40,
        critical_sqm: float = 2.50,
        rel_moderate: float = 0.45,
        rel_high: float = 0.72,
        rel_critical: float = 0.95,
        hysteresis: float = 0.08,
        min_persist_s: float = 2.0,
        deescalate_s: float = 3.0,
        cooldown_s: float = 30.0,
        min_confidence: float = 0.30,
        ema_alpha: float = 0.30,
    ) -> None:
        self.moderate_sqm = float(moderate_sqm)
        self.high_sqm = float(high_sqm)
        self.critical_sqm = float(critical_sqm)
        self.rel_moderate = float(rel_moderate)
        self.rel_high = float(rel_high)
        self.rel_critical = float(rel_critical)
        self.hysteresis = max(0.0, float(hysteresis))
        self.min_persist_s = max(0.0, float(min_persist_s))
        self.deescalate_s = max(0.0, float(deescalate_s))
        self.cooldown_s = max(0.0, float(cooldown_s))
        self.min_confidence = float(min_confidence)
        self.ema_alpha = float(ema_alpha)

        self.baseline = BaselineLearner()
        self._smooth_index: dict[str, float] = {}
        self._hist: dict[str, deque[tuple[float, float]]] = defaultdict(lambda: deque(maxlen=40))
        self._state: dict[str, Risk] = {}
        self._pending_up: dict[str, tuple[Risk, float]] = {}
        self._pending_down: dict[str, tuple[Risk, float]] = {}
        self._congestion_since: dict[str, float] = {}
        self._active_alert_level: dict[tuple[str, str], Risk] = {}
        self._last_alert_ts: dict[tuple[str, str], float] = {}

    def reset_transient(self) -> None:
        self._smooth_index.clear()
        self._hist.clear()
        self._state.clear()
        self._pending_up.clear()
        self._pending_down.clear()
        self._congestion_since.clear()

    def _raw_risk_from_index(self, idx: float) -> Risk:
        # Normalized crowd severity index: 0..1+ where 1.0 == critical ceiling
        if idx >= 1.0:
            return Risk.CRITICAL
        if idx >= 0.72:
            return Risk.HIGH
        if idx >= 0.45:
            return Risk.MODERATE
        return Risk.NORMAL

    def _level_floor(self, level: Risk) -> float:
        if level == Risk.CRITICAL:
            return 1.0
        if level == Risk.HIGH:
            return 0.72
        if level == Risk.MODERATE:
            return 0.45
        return 0.0

    def _should_emit_alert(self, zone: str, kind: str, level: Risk, now: float) -> bool:
        key = (zone, kind)
        if _RISK_ORDER[level] < _RISK_ORDER[Risk.MODERATE]:
            self._active_alert_level.pop(key, None)
            return False
        prev = self._active_alert_level.get(key)
        if prev is None:
            if key in self._last_alert_ts and (now - self._last_alert_ts[key]) < self.cooldown_s:
                return False
            self._active_alert_level[key] = level
            self._last_alert_ts[key] = now
            return True
        if _RISK_ORDER[level] > _RISK_ORDER[prev]:
            self._active_alert_level[key] = level
            self._last_alert_ts[key] = now
            return True
        if _RISK_ORDER[level] < _RISK_ORDER[prev]:
            self._active_alert_level[key] = level
        return False

    def assess_zone(
        self,
        zone: str,
        source: str,
        count: float,
        area_px: int,
        area_sqm: float | None,
        zone_tracks: Sequence[Track],
        local_conc: float,
        flow: FlowStats | None,
        behaviour: BehaviourStats | None,
        speeds: list[float],
        now: float,
        explicit_limit: int | None = None,
    ) -> ZoneAssessment:
        """Analyze all 6 crowd signals automatically and return classification & alerts."""
        mean_conf = float(np.mean([t.conf for t in zone_tracks])) if zone_tracks else 1.0
        avg_speed = float(np.mean(speeds)) if speeds else (flow.mean_mag if flow is not None else 0.0)
        speed_unit = "m/s" if (area_sqm is not None and area_sqm > 0 and speeds) else "px/s"

        density_sqm: float | None = None
        if area_sqm is not None and area_sqm > 0:
            density_sqm = float(count) / float(area_sqm)
            base_idx = _piecewise_normalize(density_sqm, self.moderate_sqm, self.high_sqm, self.critical_sqm)
            rel_conc = float(np.clip(base_idx, 0.0, 1.5))
        else:
            rel_conc = compute_relative_concentration(zone_tracks, zone_tracks, area_px)
            rel_norm = _piecewise_normalize(rel_conc, self.rel_moderate, self.rel_high, self.rel_critical)
            if explicit_limit is not None and explicit_limit > 0:
                occ_idx = float(count) / float(explicit_limit)
                base_idx = max(occ_idx, rel_norm * 0.85)
            else:
                base_idx = rel_norm

        # Temporal smoothing & rate of change
        prev_sm = self._smooth_index.get(zone, base_idx)
        sm_idx = (1.0 - self.ema_alpha) * prev_sm + self.ema_alpha * base_idx
        self._smooth_index[zone] = sm_idx

        self._hist[zone].append((now, sm_idx))
        h = self._hist[zone]
        density_slope = 0.0
        if len(h) >= 12 and (h[-1][0] - h[0][0]) >= 2.0:
            density_slope = (h[-1][1] - h[0][1]) / max(h[-1][0] - h[0][0], 0.5)

        # Learned baseline & speed restriction signal
        unusual_acc, acc_detail, slowdown_ratio = self.baseline.update(zone, source, count, avg_speed, now)

        # Combine corroborating physical cues cleanly (capped additive adjustment, never lets baseline override hard safety limits)
        cluster_boost = 0.14 * local_conc if count >= 4 else 0.0
        slowdown_boost = 0.16 * slowdown_ratio if sm_idx >= 0.35 else 0.0
        surge_boost = float(np.clip(density_slope * 1.2, 0.0, 0.14)) if len(h) >= 6 else 0.0
        conf_scale = 1.0 if mean_conf >= self.min_confidence else 0.75

        combined_idx = min(1.5, (sm_idx + cluster_boost + slowdown_boost + surge_boost) * conf_scale)
        # Hard physical safety ceiling: if calibrated physical density exceeds critical threshold, never weaken!
        if density_sqm is not None and density_sqm >= self.critical_sqm:
            combined_idx = max(combined_idx, 1.05)

        raw_risk = self._raw_risk_from_index(combined_idx)
        curr_risk = self._state.get(zone, Risk.NORMAL)

        if _RISK_ORDER[raw_risk] > _RISK_ORDER[curr_risk]:
            self._pending_down.pop(zone, None)
            if zone not in self._pending_up or self._pending_up[zone][0] != raw_risk:
                self._pending_up[zone] = (raw_risk, now)
            since = self._pending_up[zone][1]
            if (now - since) >= self.min_persist_s:
                curr_risk = raw_risk
                self._state[zone] = curr_risk
                self._pending_up.pop(zone, None)
        elif _RISK_ORDER[raw_risk] < _RISK_ORDER[curr_risk]:
            self._pending_up.pop(zone, None)
            floor = self._level_floor(curr_risk)
            if combined_idx >= (floor - self.hysteresis):
                self._pending_down.pop(zone, None)
            else:
                if zone not in self._pending_down or self._pending_down[zone][0] != raw_risk:
                    self._pending_down[zone] = (raw_risk, now)
                since = self._pending_down[zone][1]
                if (now - since) >= self.deescalate_s:
                    curr_risk = raw_risk
                    self._state[zone] = curr_risk
                    self._pending_down.pop(zone, None)
        else:
            self._pending_up.pop(zone, None)
            self._pending_down.pop(zone, None)

        if _RISK_ORDER[curr_risk] >= _RISK_ORDER[Risk.MODERATE]:
            c_start = self._congestion_since.setdefault(zone, now)
            congestion_s = now - c_start
        else:
            self._congestion_since.pop(zone, None)
            congestion_s = 0.0

        # Build human-readable primary assessment reason
        dens_str = f"{density_sqm:.2f} p/m²" if density_sqm is not None else f"{rel_conc * 100:.0f}% rel. conc."
        if curr_risk == Risk.CRITICAL:
            reason = f"Critical congestion ({dens_str}, {int(round(count))} people)"
        elif curr_risk == Risk.HIGH:
            reason = f"High crowd concentration ({dens_str}, slowdown {slowdown_ratio*100:.0f}%)"
        elif curr_risk == Risk.MODERATE:
            reason = f"Moderate crowd buildup ({dens_str})"
        else:
            reason = f"Normal flow ({dens_str})"

        sup = {
            "count": round(float(count), 1),
            "density_sqm": round(density_sqm, 3) if density_sqm is not None else None,
            "relative_conc": round(rel_conc, 3),
            "local_concentration": local_conc,
            "avg_speed": round(avg_speed, 2),
            "slowdown_ratio": slowdown_ratio,
            "density_slope": round(density_slope, 4),
            "congestion_s": round(congestion_s, 1),
            "mean_confidence": round(mean_conf, 2),
        }

        alerts: list[Alert] = []
        occ_pct = round(min(150.0, combined_idx * 100.0), 1)
        if curr_risk == Risk.CRITICAL and congestion_s >= 5.0 and self._should_emit_alert(zone, "critical_persistence", Risk.CRITICAL, now):
            alerts.append(Alert("critical_persistence", zone, f"Zone {zone}: persistent critical condition ({dens_str}, {int(round(count))} people)", Risk.CRITICAL, count=count, density_sqm=sup["density_sqm"], occupancy_pct=occ_pct, reason=reason, supporting_metrics=sup))
        elif _RISK_ORDER[curr_risk] >= _RISK_ORDER[Risk.HIGH] and self._should_emit_alert(zone, "density_high", curr_risk, now):
            alerts.append(Alert("density_high", zone, f"Zone {zone}: sustained high density ({dens_str}, {int(round(count))} people)", curr_risk, count=count, density_sqm=sup["density_sqm"], occupancy_pct=occ_pct, reason=reason, supporting_metrics=sup))

        if slowdown_ratio >= 0.45 and count >= 6 and self._should_emit_alert(zone, "movement_slowdown", Risk.HIGH if curr_risk in (Risk.HIGH, Risk.CRITICAL) else Risk.MODERATE, now):
            lvl = Risk.HIGH if curr_risk in (Risk.HIGH, Risk.CRITICAL) else Risk.MODERATE
            alerts.append(Alert("movement_slowdown", zone, f"Zone {zone}: crowd movement slowed by {slowdown_ratio*100:.0f}% vs zone baseline", lvl, count=count, density_sqm=sup["density_sqm"], occupancy_pct=occ_pct, reason="Significant crowd slowdown / flow restriction", supporting_metrics=sup))

        if density_slope >= 0.08 and count >= 6 and sm_idx >= 0.42 and self._should_emit_alert(zone, "rapid_congestion", Risk.MODERATE, now):
            alerts.append(Alert("rapid_congestion", zone, f"Zone {zone}: rapid congestion increase detected ({dens_str})", Risk.MODERATE, count=count, density_sqm=sup["density_sqm"], occupancy_pct=occ_pct, reason="Rapid density buildup", supporting_metrics=sup))

        if unusual_acc and self._should_emit_alert(zone, "unusual_accumulation", Risk.MODERATE, now):
            alerts.append(Alert("unusual_accumulation", zone, f"Zone {zone}: unusual accumulation ({acc_detail})", Risk.MODERATE, count=count, density_sqm=sup["density_sqm"], occupancy_pct=occ_pct, reason=f"Unusual accumulation ({acc_detail})", supporting_metrics=sup))

        return ZoneAssessment(
            risk=curr_risk,
            severity_score=round(combined_idx, 3),
            density_sqm=sup["density_sqm"],
            relative_concentration=round(rel_conc, 3),
            local_concentration=local_conc,
            avg_speed=round(avg_speed, 2),
            speed_unit=speed_unit,
            density_slope=round(density_slope, 4),
            congestion_duration_s=round(congestion_s, 1),
            mean_confidence=round(mean_conf, 2),
            reason=reason,
            supporting_metrics=sup,
            auto_alerts=alerts,
        )
