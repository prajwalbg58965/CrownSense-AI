import pytest
from app.core.detector import Track
from app.core.models import Risk
from app.core.risk import RiskScorer
from app.core.zones import (
    ZoneCrossingCounter,
    ZoneMap,
    ZoneSpec,
    effective_zone_capacity,
    load_zones,
    save_zones,
    validate_zone_spec,
    zone_density_display,
    zone_density_metrics,
)


def test_counts_and_deduplication_within_boundaries():
    z = ZoneMap({"L": [(0, 0), (.45, 0), (.45, 1), (0, 1)], "R": [(.55, 0), (1, 0), (1, 1), (.55, 1)]})
    assert z.count([(10, 10), (20, 50), (90, 50)], 100, 100) == {"L": 2, "R": 1}

    tracks = [
        Track(id=1, cx=10.0, cy=50.0, box=(5, 20, 15, 50)),
        Track(id=1, cx=10.0, cy=50.0, box=(5, 20, 15, 50)),  # duplicate ID ignored
        Track(id=2, cx=50.0, cy=50.0, box=(45, 20, 55, 50)),  # outside both polygons
        Track(id=3, cx=80.0, cy=50.0, box=(75, 20, 85, 50)),
    ]
    assert z.count_tracks(tracks, 100, 100) == {"L": 1, "R": 1}


def test_zone_validation_load_save_and_per_zone_limits(tmp_path):
    zones_file = tmp_path / "zones.json"
    specs = {
        "Gate": validate_zone_spec("Gate", [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]], 5),
        "Hall": validate_zone_spec("Hall", [[0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0]], 20),
    }
    save_zones(zones_file, specs)
    loaded = load_zones(zones_file, {"Fallback": [(0, 0), (1, 0), (1, 1)]}, default_limit=15)
    assert set(loaded.keys()) == {"Gate", "Hall"}
    assert loaded["Gate"].limit == 5
    assert loaded["Hall"].limit == 20

    zmap = ZoneMap(loaded)
    scorer = RiskScorer(zone_limit=15, zone_limits=zmap.limits, confirm_frames=1, deescalate_frames=1)
    assert scorer.update("Gate", 7)[1] == Risk.CRITICAL
    assert scorer.update("Hall", 12)[1] == Risk.MODERATE
    assert scorer.update("Hall", 4)[1] == Risk.NORMAL

    cap_explicit, src1 = effective_zone_capacity(20, area_px=500_000)
    assert cap_explicit == 20.0 and src1 == "zone_capacity"
    cap_sqm, src2 = effective_zone_capacity(None, area_px=500_000, area_sqm=12.0, people_per_sqm=2.0)
    assert cap_sqm == 24.0 and src2 == "area_sqm_estimate"
    cap_px, src3 = effective_zone_capacity(0, area_px=400_000, people_per_100k_px=15.0)
    assert cap_px == 60.0 and src3 == "density_estimate"

    phys = zone_density_display(count=10.0, area_px=400_000, area_sqm=20.0)
    assert phys["density_is_physical"] is True
    assert phys["density_unit"] == "people/m2"
    assert phys["density_value"] == pytest.approx(0.5)

    img_est = zone_density_display(count=10.0, area_px=400_000, area_sqm=None)
    assert img_est["density_is_physical"] is False
    assert "est." in img_est["density_unit"]
    assert img_est["density_value"] == pytest.approx(2.5)

    with pytest.raises(ValueError):
        validate_zone_spec("Gate", [[0.0, 0.0], [0.2, 0.0], [0.2, 0.2]], 5, existing_names=["Gate"])
    with pytest.raises(ValueError):
        validate_zone_spec("BadPts", [[0.0, 0.0], [0.5, 0.5]], 5)
    with pytest.raises(ValueError):
        validate_zone_spec("OutOfRange", [[0.0, 0.0], [1.2, 0.0], [0.5, 0.5]], 5)
    with pytest.raises(ValueError):
        validate_zone_spec("BadLimit", [[0.0, 0.0], [0.5, 0.0], [0.5, 0.5]], 0)


def test_zone_area_and_density_metrics():
    z = ZoneMap({"L": [(0, 0), (.5, 0), (.5, 1), (0, 1)], "R": [(.5, 0), (1, 0), (1, 1), (.5, 1)]})
    areas = z.areas(100, 200)
    assert areas["L"] > 9000 and areas["R"] > 9000
    per_1k, norm = zone_density_metrics(count=10.0, area_px=10000, high_density_per_1k=2.0)
    assert per_1k == pytest.approx(1.0)
    assert norm == pytest.approx(0.5)
    assert zone_density_metrics(count=10.0, area_px=0) == (0.0, 0.0)


def test_zone_crossing_counter_in_out():
    z = ZoneMap({"L": [(0, 0), (.5, 0), (.5, 1), (0, 1)], "R": [(.5, 0), (1, 0), (1, 1), (.5, 1)]})
    counter = ZoneCrossingCounter(z.zones.keys())

    # Frame 1: track 1 in L, track 2 in R (initial placement -> 0 crossings)
    c1 = counter.update(
        [Track(1, 20.0, 50.0, (10, 20, 30, 50)), Track(2, 80.0, 50.0, (70, 20, 90, 50))],
        z, 100, 100,
    )
    assert c1 == {"L": (0, 0), "R": (0, 0)}

    # Frame 2: track 1 crosses from L -> R (L out+1, R in+1)
    c2 = counter.update(
        [Track(1, 60.0, 50.0, (50, 20, 70, 50)), Track(2, 80.0, 50.0, (70, 20, 90, 50))],
        z, 100, 100,
    )
    assert c2 == {"L": (0, 1), "R": (1, 0)}

    # Frame 3: track 1 crosses back R -> L (R out+1, L in+1)
    c3 = counter.update(
        [Track(1, 25.0, 50.0, (15, 20, 35, 50))],
        z, 100, 100,
    )
    assert c3 == {"L": (1, 1), "R": (1, 1)}
