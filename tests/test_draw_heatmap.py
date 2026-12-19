import numpy as np
from app.core.detector import Track
from app.core.draw import annotate_frame, draw_flow_arrows, draw_tracks, draw_zones
from app.core.heatmap import Heatmap
from app.core.zones import ZoneMap


def test_draw_shapes_and_immutability():
    frame = np.zeros((120, 160, 3), dtype=np.uint8)
    original = frame.copy()
    zones = {"A": [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)]}
    counts = {"A": 2}
    tracks = [Track(id=7, cx=40.0, cy=90.0, box=(25, 40, 55, 90))]

    z_out = draw_zones(frame, zones, counts, risks={"A": "medium"})
    assert z_out.shape == frame.shape
    assert z_out.dtype == np.uint8
    assert np.any(z_out != frame)

    t_out = draw_tracks(frame, tracks)
    assert t_out.shape == frame.shape
    assert t_out.dtype == np.uint8
    assert np.any(t_out != frame)

    full = annotate_frame(frame, zones, counts, tracks, risks={"A": "high"})
    assert full.shape == frame.shape
    assert full.dtype == np.uint8
    assert np.array_equal(frame, original)


def test_heatmap_shapes_decay_and_overlay():
    hm = Heatmap(decay=0.5, blur_ksize=15, alpha=0.5, point_radius=5)
    frame = np.full((100, 140, 3), 30, dtype=np.uint8)

    empty_overlay = hm.overlay(frame)
    assert empty_overlay.shape == frame.shape
    assert empty_overlay.dtype == np.uint8
    assert np.array_equal(empty_overlay, frame)

    grid1 = hm.update([(70.0, 50.0)], 140, 100)
    assert grid1.shape == (100, 140)
    assert grid1.dtype == np.float32
    peak1 = float(grid1.max())
    assert peak1 > 0.0

    grid2 = hm.update([], 140, 100)
    assert grid2.shape == (100, 140)
    assert np.isclose(float(grid2.max()), peak1 * 0.5)

    out = hm.overlay(frame, [(70.0, 50.0)])
    assert out.shape == frame.shape
    assert out.dtype == np.uint8
    assert np.any(out != frame)

    resized = hm.update([(10.0, 10.0)], 80, 60)
    assert resized.shape == (60, 80)


def test_heatmap_zone_intensities_and_hottest_zone():
    zmap = ZoneMap({
        "A": [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)],
        "B": [(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)],
    })
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    masks = zmap.masks(100, 200)

    # Point heatmap: cluster points in B
    hm = Heatmap(decay=0.9, blur_ksize=15, alpha=0.5, point_radius=6)
    hm.overlay(frame, points=[(150.0, 50.0), (155.0, 52.0), (160.0, 48.0)])
    intensities, hottest = hm.zone_intensities(masks)
    assert hottest == "B"
    assert intensities["B"] > intensities["A"]

    # DM-Count density_map overrides point heatmap
    dmap = np.zeros((100, 200), dtype=np.float32)
    dmap[20:80, 20:80] = 0.05  # hot inside A
    hm.overlay(frame, density_map=dmap)
    dm_intensities, dm_hottest = hm.zone_intensities(masks)
    assert dm_hottest == "A"
    assert dm_intensities["A"] > dm_intensities["B"]


def test_draw_flow_arrows():
    frame = np.zeros((120, 200, 3), dtype=np.uint8)
    zones = {"A": [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)]}
    still = draw_flow_arrows(frame, zones, {"A": (0.0, 0.0)})
    assert np.array_equal(still, frame)
    moving = draw_flow_arrows(frame, zones, {"A": (3.0, 1.5)})
    assert moving.shape == frame.shape
    assert np.any(moving != frame)


def test_draw_tracks_fading_and_debug_overlay():
    frame = np.zeros((160, 240, 3), dtype=np.uint8)
    fresh = Track(id=1, cx=50.0, cy=100.0, box=(30, 40, 70, 100), age_ms=0.0, state="matched")
    aged = Track(id=2, cx=150.0, cy=100.0, box=(130, 40, 170, 100), age_ms=650.0, state="coasting")

    out_fresh = draw_tracks(frame, [fresh], max_box_age_ms=700.0, debug=False)
    out_aged = draw_tracks(frame, [aged], max_box_age_ms=700.0, debug=False)
    # Aged box fades (lower total intensity added onto black background)
    assert int(out_aged.sum()) < int(out_fresh.sum())

    out_debug = draw_tracks(frame, [fresh, aged], max_box_age_ms=700.0, debug=True)
    assert out_debug.shape == frame.shape
    assert np.any(out_debug != out_fresh)
