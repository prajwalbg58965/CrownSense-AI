import json
import numpy as np
import pytest
from app.core.calibration import (
    CalibrationProfile,
    load_calibration,
    save_calibration,
    validate_calibration_payload,
)
from app.core.detector import Track
from app.core.flow import FlowStats
from app.core.intelligence import CrowdIntelligenceEngine, compute_local_concentration
from app.core.models import Risk
from app.core.storage import CrowdDatabase
from app.core.zones import ZoneMap


def test_homography_and_reference_scale_calibration(tmp_path):
    # Map center square [0.25..0.75] x [0.25..0.75] to 10m x 10m world rectangle (area = 100 m^2)
    prof = validate_calibration_payload({
        "mode": "homography",
        "image_points": [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]],
        "width_m": 10.0,
        "height_m": 10.0,
    })
    assert prof.is_calibrated is True
    area = prof.polygon_area_sqm([(0.25, 0.25), (0.75, 0.25), (0.75, 0.75), (0.25, 0.75)], 1000, 1000)
    assert area == pytest.approx(100.0, rel=1e-3)

    # Full frame covers twice width and twice height -> 400 m^2
    full_area = prof.polygon_area_sqm([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)], 1000, 1000)
    assert full_area == pytest.approx(400.0, rel=1e-2)

    # Speed over 0.5m image distance (250px out of 500px=10m -> 5m) in 2.0s = 2.5 m/s
    mps = prof.speed_to_mps((250.0, 250.0), (500.0, 250.0), dt_s=2.0, frame_width=1000, frame_height=1000)
    assert mps == pytest.approx(2.5, rel=1e-2)

    cpath = tmp_path / "cal.json"
    save_calibration(cpath, prof)
    loaded = load_calibration(cpath)
    assert loaded.is_calibrated and loaded.width_m == 10.0


def test_local_concentration_clusters_vs_dispersed():
    zmap = ZoneMap({"A": [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]})
    clustered = [
        Track(i, 200.0 + i * 5.0, 250.0, (185, 170, 215, 250), conf=0.9)
        for i in range(6)
    ]
    dispersed = [
        Track(i, 60.0 + i * 160.0, 250.0, (45, 170, 75, 250), conf=0.9)
        for i in range(6)
    ]
    c_tight = compute_local_concentration(clustered, zmap, 1000, 500)["A"]
    c_wide = compute_local_concentration(dispersed, zmap, 1000, 500)["A"]
    assert c_tight > c_wide and c_tight > 0.7


def test_automatic_crowd_intelligence_and_safety_ceiling():
    eng = CrowdIntelligenceEngine(
        moderate_sqm=0.50,
        high_sqm=1.40,
        critical_sqm=2.50,
        min_persist_s=1.0,
        deescalate_s=1.0,
        hysteresis=0.05,
        cooldown_s=30.0,
        ema_alpha=1.0,  # immediate density response for deterministic test
    )

    def _step(count, t, speed=1.2):
        tracks = [Track(i, 100.0 + i, 200.0, (90, 120, 110, 200), conf=0.9) for i in range(count)]
        return eng.assess_zone(
            zone="A",
            source="cam1",
            count=count,
            area_px=200_000,
            area_sqm=20.0,  # calibrated 20 m^2 -> 2.5 p/m^2 = 50 people
            zone_tracks=tracks,
            local_conc=0.1,
            flow=FlowStats(mean_mag=speed, entropy=0.1, stampede=0.0),
            behaviour=None,
            speeds=[speed] * min(count, 5),
            now=t,
            explicit_limit=None,  # NO manual limit entered!
        )

    # Low population (6 / 20 m^2 = 0.30 p/m^2) -> NORMAL
    a0 = _step(6, 0.0)
    assert a0.risk == Risk.NORMAL
    assert a0.density_sqm == pytest.approx(0.30)

    # Sustained moderate density (18 / 20 m^2 = 0.90 p/m^2) -> MODERATE after persistence
    assert _step(18, 1.0).risk == Risk.NORMAL
    assert _step(18, 2.2).risk == Risk.MODERATE

    # Sustained critical density (52 / 20 m^2 = 2.60 p/m^2) -> CRITICAL safety ceiling cannot be bypassed
    # Even if baseline was pushed higher beforehand, critical physical density enforces CRITICAL
    _step(52, 3.0)
    crit = _step(52, 4.2)
    assert crit.risk == Risk.CRITICAL
    assert any(al.kind == "density_high" for al in crit.auto_alerts)

    # Crowd disperses -> automatic de-escalation back down
    _step(4, 5.0)
    after = _step(4, 6.2)
    assert after.risk == Risk.NORMAL


def test_sqlite_storage_telemetry_incidents_and_baselines(tmp_path):
    db = CrowdDatabase(tmp_path / "test.db")
    try:
        db.insert_telemetry_batch([
            (100.0, "cam0", "A", 12.0, 0.60, 0.35, 1.1, "moderate"),
            (101.0, "cam0", "B", 4.0, None, 0.12, 0.8, "normal"),
        ])
        rows = db.query_telemetry(since_ts=50.0, limit=10)
        assert len(rows) == 2
        assert rows[0]["zone"] == "A" and rows[0]["density_sqm"] == pytest.approx(0.60)
    finally:
        db.close()
