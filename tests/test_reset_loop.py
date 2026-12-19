from types import SimpleNamespace
import numpy as np
from fastapi.testclient import TestClient
from app.config import Config
from app.core.behaviour import BehaviourAnalyzer
from app.core.detector import PersonTracker, Track, create_byte_tracker
from app.core.flow import OpticalFlowAnalyzer
from app.core.heatmap import Heatmap
from app.core.risk import RiskScorer, SpeedTracker
from app.core.zones import ZoneCrossingCounter, ZoneMap
from app.main import app
from app.pipeline import is_live_camera, reset_playback_state
from app.state import STATE


def test_loop_video_config_default_and_is_live_camera():
    cfg = Config()
    assert cfg.loop_video is True
    assert is_live_camera("0") is True
    assert is_live_camera(0) is True
    assert is_live_camera("rtsp://192.168.1.10/stream") is True
    assert is_live_camera("data/videos/sample.mp4") is False


def test_reset_playback_state_clears_stream_state_but_keeps_baselines():
    zones = {
        "A": [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)],
        "B": [(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)],
    }
    zmap = ZoneMap(zones)
    scorer = RiskScorer(zone_limit=15)
    speed_tracker = SpeedTracker()
    behaviour = BehaviourAnalyzer(min_age_frames=2)
    flow = OpticalFlowAnalyzer(zones, target_width=160, every_n_frames=1)
    crossing = ZoneCrossingCounter(zones.keys())
    heatmap = Heatmap(decay=0.9, blur_ksize=15, point_radius=5)

    tracker = PersonTracker.__new__(PersonTracker)
    tracker.conf = 0.2
    tracker.tiling_mode = "on"
    tracker._byte_tracker = create_byte_tracker(0.2)
    tracker.model = SimpleNamespace(predictor=object())
    old_bt = tracker._byte_tracker

    # Populate state across frames
    f1 = np.zeros((100, 200, 3), dtype=np.uint8)
    f2 = np.full((100, 200, 3), 25, dtype=np.uint8)
    t_a = Track(1, 20.0, 50.0, (10, 20, 30, 50))
    t_b = Track(1, 150.0, 50.0, (140, 20, 160, 50))
    speed_tracker.update([t_a], zmap, 200, 100, now=0.0)
    speed_tracker.update([t_b], zmap, 200, 100, now=1.0)
    behaviour.update([t_a], zmap, 200, 100)
    behaviour.update([t_b], zmap, 200, 100)
    crossing.update([t_a], zmap, 200, 100)
    crossing.update([t_b], zmap, 200, 100)
    flow.update(f1)
    flow.update(f2)
    heatmap.overlay(f1, points=[(20.0, 50.0)])
    scorer.update("A", 12)
    scorer.update("A", 14)

    assert crossing.out_counts["A"] == 1
    assert crossing.in_counts["B"] == 1
    assert heatmap._grid is not None
    assert len(scorer.count_hist["A"]) == 2

    reset_playback_state(tracker, speed_tracker, behaviour, flow, crossing, heatmap)

    assert tracker._byte_tracker is not old_bt
    assert tracker.model.predictor is None
    assert speed_tracker._prev == {}
    assert behaviour._tracks == {}
    assert behaviour._frame_idx == 0
    assert flow._prev_gray is None
    assert flow._frame_idx == 0
    assert crossing.in_counts == {"A": 0, "B": 0}
    assert crossing.out_counts == {"A": 0, "B": 0}
    assert heatmap._grid is None
    assert heatmap._last_norm is None
    # Baseline history in RiskScorer is preserved
    assert list(scorer.count_hist["A"]) == [12, 14]


def test_stream_status_exposed_in_api_state():
    client = TestClient(app)
    orig = STATE.stream_status
    try:
        for st in ("live", "disconnected", "ended"):
            STATE.set_stream_status(st)
            res = client.get("/api/state")
            assert res.status_code == 200
            assert res.json()["stream_status"] == st
    finally:
        STATE.set_stream_status(orig)
