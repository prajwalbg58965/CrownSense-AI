import cv2
import numpy as np
from app.core.behaviour import BehaviourAnalyzer
from app.core.detector import Track
from app.core.flow import FlowStats, OpticalFlowAnalyzer
from app.core.models import Risk
from app.core.risk import RiskScorer
from app.core.zones import ZoneMap

_ZONES = {"A": [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]}


def _textured_bgr(height: int = 360, width: int = 640, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.zeros((height, width, 3), dtype=np.uint8)
    for _ in range(250):
        cx = int(rng.integers(0, width))
        cy = int(rng.integers(0, height))
        rad = int(rng.integers(4, 14))
        col = tuple(int(c) for c in rng.integers(100, 255, size=3))
        cv2.circle(img, (cx, cy), rad, col, -1)
    return img


def test_flow_static_uniform_shift_and_random_noise():
    base = _textured_bgr()
    shifted = np.roll(base, 6, axis=1)

    flow_static = OpticalFlowAnalyzer(_ZONES, target_width=480, every_n_frames=1)
    flow_static.update(base)
    s_static = flow_static.update(base)["A"]
    assert s_static.mean_mag < 0.1
    assert s_static.entropy == 0.0
    assert s_static.stampede == 0.0

    flow_shift = OpticalFlowAnalyzer(_ZONES, target_width=480, every_n_frames=1)
    flow_shift.update(base)
    s_shift = flow_shift.update(shifted)["A"]
    assert s_shift.mean_mag > 1.5
    assert s_shift.stampede > 0.5
    assert s_shift.entropy < 0.5

    rng = np.random.default_rng(7)
    n1 = rng.integers(0, 256, (360, 640, 3), dtype=np.uint8)
    n2 = rng.integers(0, 256, (360, 640, 3), dtype=np.uint8)
    flow_noise = OpticalFlowAnalyzer(_ZONES, target_width=480, every_n_frames=1)
    flow_noise.update(n1)
    s_noise = flow_noise.update(n2)["A"]
    assert s_noise.entropy > 0.75
    assert s_noise.entropy > s_shift.entropy
    assert s_noise.stampede < s_shift.stampede


def test_flow_every_n_frames_caches_intermediate():
    base = _textured_bgr()
    shifted = np.roll(base, 6, axis=1)
    analyzer = OpticalFlowAnalyzer(_ZONES, target_width=480, every_n_frames=3)

    s0 = analyzer.update(base)["A"]     # frame 0: baseline stored
    s1 = analyzer.update(shifted)["A"]  # frame 1: skipped -> cached
    s2 = analyzer.update(shifted)["A"]  # frame 2: skipped -> cached
    assert s1 == s0 and s2 == s0

    s3 = analyzer.update(shifted)["A"]  # frame 3: computed
    assert s3.mean_mag > 0.5
    assert s3.stampede > 0.3


def test_flow_fixed_time_step_scales_speed_by_elapsed_time():
    base = _textured_bgr()
    shifted = np.roll(base, 6, axis=1)

    # 6 px shift over 0.25 s vs 0.50 s -> 0.25 s rate should be ~2x faster (px/s)
    fast_dt = OpticalFlowAnalyzer(_ZONES, target_width=480, interval_s=0.25, mag_thresh=4.0)
    fast_dt.update(base, now=0.0)
    skipped = fast_dt.update(shifted, now=0.10)["A"]  # dt < interval_s -> cached 0.0
    assert skipped.mean_mag == 0.0
    s_fast = fast_dt.update(shifted, now=0.25)["A"]

    slow_dt = OpticalFlowAnalyzer(_ZONES, target_width=480, interval_s=0.25, mag_thresh=4.0)
    slow_dt.update(base, now=0.0)
    s_slow = slow_dt.update(shifted, now=0.50)["A"]

    assert s_fast.mean_mag > 1.7 * s_slow.mean_mag
    assert s_fast.mean_dx > 0.0 and s_slow.mean_dx > 0.0


def test_behaviour_ignores_churned_ids_and_detects_loiterer_walker_runner():
    zmap = ZoneMap(_ZONES)
    ba = BehaviourAnalyzer(min_age_frames=30, dwell_disp_px=25.0, min_step_px=8.0, turn_stride=5)

    # Churned stationary IDs (< 30 frames each) should be ignored completely
    for f in range(40):
        churned = Track(id=100 + (f // 10), cx=50.0, cy=50.0, box=(40, 20, 60, 50))
        stats = ba.update([churned], zmap, 640, 480)["A"]
        assert stats.mature_tracks == 0
        assert stats.dwell_ratio == 0.0
        assert stats.turn_ratio == 0.0

    # Fresh analyzer with 3 persistent tracks: loiterer (id=1), walker (id=2), runner with sharp turn (id=3)
    ba2 = BehaviourAnalyzer(min_age_frames=30, dwell_disp_px=25.0, min_step_px=8.0, turn_stride=5)
    for f in range(36):
        loiterer = Track(id=1, cx=100.0 + (f % 2), cy=100.0, box=(90, 60, 110, 100))
        walker = Track(id=2, cx=100.0 + 3.0 * f, cy=200.0, box=(90, 160, 110, 200))
        # Runner moves right fast, then reverses direction at frame 30
        rx = 100.0 + (12.0 * f if f < 30 else 12.0 * 29 - 12.0 * (f - 29))
        runner = Track(id=3, cx=rx, cy=300.0, box=(int(rx) - 10, 260, int(rx) + 10, 300))
        stats = ba2.update([loiterer, walker, runner], zmap, 640, 480)["A"]

    assert stats.mature_tracks == 3
    assert stats.loitering_count == 1
    assert stats.erratic_count == 1
    assert np.isclose(stats.dwell_ratio, 1.0 / 3.0)
    assert np.isclose(stats.turn_ratio, 1.0 / 3.0)


def test_risk_scorer_separates_occupancy_from_abnormal_movement():
    # Directional fast movement triggers abnormal_reason separately without claiming stampede from count alone
    scorer_run = RiskScorer(zone_limit=10, confirm_frames=2, abnormal_min_count=3)
    for _ in range(2):
        score, level = scorer_run.update(
            "A",
            count=6,
            speeds=[200.0, 220.0],
            flow=FlowStats(mean_mag=4.0, entropy=0.15, stampede=0.8),
        )
    assert level == Risk.MODERATE
    assert score >= 0.6
    assert scorer_run.has_sustained_abnormal("A") is True
    assert "rapid directional movement" in scorer_run.abnormal_reason("A")
    assert "occupancy" in scorer_run.cause("A")

    # Erratic / chaotic movement triggers separate abnormal_reason
    scorer_chaos = RiskScorer(zone_limit=10, flow_chaos_mag=1.0, confirm_frames=2, abnormal_min_count=3)
    for _ in range(2):
        _, level_chaos = scorer_chaos.update(
            "A",
            count=8,
            flow=FlowStats(mean_mag=2.2, entropy=0.95, stampede=0.1),
        )
    assert level_chaos == Risk.HIGH
    assert scorer_chaos.has_sustained_abnormal("A") is True
    assert "erratic or chaotic movement" in scorer_chaos.abnormal_reason("A")

    # Rapid count increase alone does NOT invent a movement anomaly
    scorer_count = RiskScorer(zone_limit=10, confirm_frames=2, abnormal_min_count=3)
    for _ in range(5):
        scorer_count.update("A", count=1)
    for _ in range(2):
        _, level_high = scorer_count.update("A", count=9)
    assert level_high == Risk.CRITICAL
    assert scorer_count.has_sustained_abnormal("A") is False
