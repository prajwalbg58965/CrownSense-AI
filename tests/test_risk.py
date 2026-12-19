import pytest
from app.core.detector import Track, TrackFilter
from app.core.models import Risk
from app.core.risk import ConditionAlertGate, RiskScorer, SpeedTracker, SustainedOvercrowdingGate
from app.core.zones import ZoneMap


def test_four_level_occupancy_thresholds_and_documented_capacity():
    s = RiskScorer(zone_limit=100, confirm_frames=1, deescalate_frames=1, hysteresis_pct=0.0)
    assert s.update("Z", 35)[1] == Risk.NORMAL      # < 55% -> NORMAL
    assert s.update("Z", 62)[1] == Risk.MODERATE    # 55..75% -> MODERATE
    assert s.update("Z", 82)[1] == Risk.HIGH        # 75..90% -> HIGH
    assert s.update("Z", 92)[1] == Risk.CRITICAL    # >= 90% -> CRITICAL

    from app.core.flow import FlowStats
    s_noise = RiskScorer(zone_limit=40, confirm_frames=2, abnormal_min_count=5)
    for _ in range(3):
        _, lvl = s_noise.update("A", count=12, flow=FlowStats(mean_mag=25.0, entropy=0.9, stampede=0.4))
    assert lvl == Risk.NORMAL


def test_confirmation_frames_hysteresis_and_deescalation():
    s = RiskScorer(
        zone_limit=100,
        confirm_frames=3,
        deescalate_frames=2,
        hysteresis_pct=5.0,
    )
    assert s.update("A", 65)[1] == Risk.NORMAL
    assert s.update("A", 65)[1] == Risk.NORMAL
    assert s.update("A", 65)[1] == Risk.MODERATE

    assert s.update("A", 52)[1] == Risk.MODERATE

    assert s.update("A", 20)[1] == Risk.MODERATE
    assert s.update("A", 20)[1] == Risk.NORMAL


def test_condition_alert_gate_prevents_duplicate_spam_and_tracks_escalation():
    gate = ConditionAlertGate(cooldown_s=30.0)
    assert gate.should_emit("A", "overcrowding", Risk.NORMAL, now=1.0) is False

    assert gate.should_emit("A", "overcrowding", Risk.MODERATE, now=3.0) is True
    assert gate.should_emit("A", "overcrowding", Risk.MODERATE, now=4.0) is False
    assert gate.should_emit("A", "overcrowding", Risk.MODERATE, now=40.0) is False

    assert gate.should_emit("A", "overcrowding", Risk.HIGH, now=45.0) is True
    assert gate.should_emit("A", "overcrowding", Risk.HIGH, now=46.0) is False
    assert gate.should_emit("A", "overcrowding", Risk.CRITICAL, now=47.0) is True

    assert gate.should_emit("A", "overcrowding", Risk.NORMAL, now=50.0) is False
    assert gate.should_emit("A", "overcrowding", Risk.MODERATE, now=60.0) is False
    assert gate.should_emit("A", "overcrowding", Risk.MODERATE, now=90.0) is True


def test_speed_tracker_groups_by_zone():
    zmap = ZoneMap({
        "L": [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)],
        "R": [(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)],
    })
    st = SpeedTracker()
    t0 = [
        Track(id=1, cx=10.0, cy=50.0, box=(5, 20, 15, 50)),
        Track(id=2, cx=70.0, cy=50.0, box=(65, 20, 75, 50)),
    ]
    initial = st.update(t0, zmap, 100, 100, now=0.0)
    assert initial == {"L": [], "R": []}

    t1 = [
        Track(id=1, cx=30.0, cy=50.0, box=(25, 20, 35, 50)),  # 20 px/s in L
        Track(id=2, cx=70.0, cy=90.0, box=(65, 60, 75, 90)),  # 40 px/s in R
    ]
    grouped = st.update(t1, zmap, 100, 100, now=1.0)
    assert grouped["L"] == pytest.approx([20.0])
    assert grouped["R"] == pytest.approx([40.0])


def test_speed_tracker_assigns_to_current_zone_only():
    zmap = ZoneMap({
        "L": [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)],
        "R": [(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)],
    })
    st = SpeedTracker()
    st.update([Track(id=5, cx=45.0, cy=50.0, box=(40, 20, 50, 50))], zmap, 100, 100, now=0.0)
    grouped = st.update([Track(id=5, cx=65.0, cy=50.0, box=(60, 20, 70, 50))], zmap, 100, 100, now=1.0)
    assert grouped["L"] == []
    assert grouped["R"] == pytest.approx([20.0])


def test_speed_tracker_scales_by_actual_elapsed_time():
    zmap = ZoneMap({"A": [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]})
    st = SpeedTracker()
    st.update([Track(id=1, cx=10.0, cy=50.0, box=(5, 20, 15, 50))], zmap, 100, 100, now=10.0)
    s_half = st.update([Track(id=1, cx=40.0, cy=50.0, box=(35, 20, 45, 50))], zmap, 100, 100, now=10.5)
    assert s_half["A"] == pytest.approx([60.0])
    s_two = st.update([Track(id=1, cx=70.0, cy=50.0, box=(65, 20, 75, 50))], zmap, 100, 100, now=12.5)
    assert s_two["A"] == pytest.approx([15.0])


def test_sustained_overcrowding_gate_hold_flicker_and_cooldown():
    gate = SustainedOvercrowdingGate(hold_s=3.0, cooldown_s=30.0)
    assert gate.check("A", 16, 15, now=0.0) is False
    assert gate.check("A", 16, 15, now=2.0) is False
    assert gate.check("A", 14, 15, now=2.5) is False

    assert gate.check("A", 16, 15, now=5.0) is False
    assert gate.check("A", 17, 15, now=7.9) is False
    assert gate.check("A", 18, 15, now=8.0) is True
    assert gate.check("A", 18, 15, now=15.0) is False  # same ongoing condition suppressed
    assert gate.check("A", 10, 15, now=35.0) is False  # clears
    assert gate.check("A", 18, 15, now=40.0) is False  # hold starts
    assert gate.check("A", 18, 15, now=43.5) is True   # re-triggers after clear + cooldown


def test_track_filter_suppresses_duplicate_overlapping_ids():
    tf = TrackFilter(min_hits=2, create_conf=0.35, max_missed=1, duplicate_iou_thresh=0.65, duplicate_iomin_thresh=0.70)
    # Two track IDs covering the exact same person bounding box, plus a partial upper-torso box
    t_a = Track(id=1, cx=50.0, cy=100.0, box=(30, 40, 70, 100), conf=0.90)
    t_b = Track(id=2, cx=51.0, cy=100.0, box=(31, 41, 71, 100), conf=0.60)
    t_partial = Track(id=3, cx=50.0, cy=70.0, box=(34, 42, 66, 72), conf=0.55)
    tf.update([t_a, t_b, t_partial])
    active = tf.update([t_a, t_b, t_partial])
    assert len(active) == 1
    assert active[0].id == 1

    # Missed tracks stay in active_tracks for visual continuity, but counted_tracks returns matched-only
    tf.update([])
    assert len(tf.active_tracks()) == 1
    assert tf.counted_tracks() == []
