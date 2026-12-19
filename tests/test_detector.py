from types import SimpleNamespace
import numpy as np
import pytest
import torch
from app.config import Config
from app.core.detector import (
    PersonTracker,
    Track,
    create_byte_tracker,
    downscale_frame,
    filter_interior_border_boxes,
    filter_min_height,
    filter_valid_person_boxes,
    generate_tiles,
    merge_detections,
    scale_boxes,
    scale_tracks,
    shift_boxes,
    should_skip_tiling,
    suppress_contained_boxes,
    tracks_from_byte_tracker,
)


def test_config_detector_defaults():
    cfg = Config()
    assert cfg.model_path == "yolov8m.pt"
    assert cfg.imgsz == 1280
    assert cfg.conf == 0.14
    assert cfg.nms_iou == 0.60
    assert cfg.use_half is True
    assert cfg.tiling == "auto"
    assert cfg.tile_size == 640
    assert cfg.tile_overlap == 0.25
    assert cfg.sahi_interval == 3
    assert cfg.min_box_height == 14
    assert cfg.min_box_width == 8
    assert cfg.max_box_aspect_ratio == 1.8
    assert cfg.tile_iomin_thresh == 0.72
    assert cfg.tile_auto_median_height == 120.0
    assert cfg.processing_width == 1280
    assert cfg.stream_width == 960
    assert cfg.stream_jpeg_quality == 75
    assert cfg.detect_every_n == 2
    assert cfg.stream_mode == "sync"
    assert cfg.device == "auto"


def test_downscale_and_coordinate_scaling():
    wide = np.zeros((1080, 2320, 3), dtype=np.uint8)
    ds = downscale_frame(wide, max_width=1280)
    assert ds.shape[1] == 1280
    assert ds.shape[0] == 596  # round(1080 * 1280 / 2320)

    small = np.zeros((480, 640, 3), dtype=np.uint8)
    assert downscale_frame(small, max_width=1280) is small

    boxes = np.array([[232, 108, 464, 324]], dtype=np.float32)
    scaled_b = scale_boxes(boxes, src_size=(2320, 1080), dst_size=(1160, 540))
    assert np.allclose(scaled_b, [[116.0, 54.0, 232.0, 162.0]])

    tracks = [Track(id=3, cx=1160.0, cy=540.0, box=(1000, 200, 1320, 540))]
    scaled_t = scale_tracks(tracks, src_size=(2320, 1080), dst_size=(1160, 540))
    assert len(scaled_t) == 1
    assert scaled_t[0].id == 3
    assert scaled_t[0].cx == pytest.approx(580.0)
    assert scaled_t[0].cy == pytest.approx(270.0)
    assert scaled_t[0].box == (500, 100, 660, 270)


def test_generate_tiles_2k_coverage_and_overlap():
    tiles = generate_tiles(2320, 1080, tile_size=960, overlap=0.2)
    assert len(tiles) == 6  # 3 columns x 2 rows at 960x960
    for x1, y1, x2, y2 in tiles:
        assert 0 <= x1 < x2 <= 2320
        assert 0 <= y1 < y2 <= 1080
        assert x2 - x1 == 960
        assert y2 - y1 == 960

    xs = sorted({t[0] for t in tiles})
    ys = sorted({t[1] for t in tiles})
    assert xs[0] == 0 and xs[-1] + 960 == 2320
    assert ys[0] == 0 and ys[-1] + 960 == 1080
    for a, b in zip(xs, xs[1:]):
        assert (a + 960) - b >= 192  # >= 20% of 960


def test_generate_tiles_small_frame():
    assert generate_tiles(320, 240, tile_size=960, overlap=0.2) == [(0, 0, 320, 240)]


def test_shift_boxes_and_empty():
    local = np.array([[10, 20, 50, 90], [0, 5, 25, 60]], dtype=np.float32)
    shifted = shift_boxes(local, 512, 440)
    assert shifted.tolist() == [[522, 460, 562, 530], [512, 445, 537, 500]]

    empty = shift_boxes(np.empty((0, 4), dtype=np.float32), 100, 200)
    assert empty.shape == (0, 4)


def test_filter_interior_border_boxes():
    # Tile (0, 0, 960, 960) in a 1600x1080 frame: left & top are frame edges, right & bottom are interior
    tile_tl = (0, 0, 960, 960)
    boxes = np.array(
        [
            [0.5, 1.0, 60.0, 140.0],     # touches frame left & top edges -> KEEP
            [900.0, 200.0, 959.0, 340.0],  # touches interior right edge (within 2 px of 960) -> DROP
            [300.0, 820.0, 360.0, 959.5],  # touches interior bottom edge -> DROP
            [400.0, 400.0, 450.0, 520.0],  # strictly inside -> KEEP
        ],
        dtype=np.float32,
    )
    scores = np.array([0.8, 0.9, 0.85, 0.7], dtype=np.float32)
    kept_b, kept_s = filter_interior_border_boxes(boxes, scores, tile=tile_tl, frame_size=(1600, 1080), margin=2.0)
    assert len(kept_b) == 2
    assert kept_s.tolist() == pytest.approx([0.8, 0.7])

    # Rightmost tile (640, 0, 1600, 960): right edge IS frame edge, left edge IS interior
    tile_tr = (640, 0, 1600, 960)
    boxes_tr = np.array(
        [
            [1.0, 100.0, 50.0, 220.0],    # touches interior left edge -> DROP
            [910.0, 100.0, 959.5, 220.0],  # touches frame right edge -> KEEP
        ],
        dtype=np.float32,
    )
    kept_tr, _ = filter_interior_border_boxes(
        boxes_tr, np.array([0.8, 0.85], dtype=np.float32), tile=tile_tr, frame_size=(1600, 1080), margin=2.0
    )
    assert len(kept_tr) == 1
    assert kept_tr[0, 0] == pytest.approx(910.0)


def test_partial_box_inside_full_box_removed_and_min_height():
    # Full-frame box [100, 100, 220, 420] (conf 0.80) vs partial upper-body stub [110, 105, 210, 240] (conf 0.75)
    # IoU = 13500 / 38400 = 0.35 (passes standard NMS), but IoMin = 13500 / 13500 = 1.0 > 0.7 -> removed
    boxes = np.array(
        [
            [100, 100, 220, 420],
            [110, 105, 210, 240],
            [300, 100, 340, 220],  # separate person -> kept
            [400, 100, 420, 112],  # height 12 < min_height 20 -> dropped
        ],
        dtype=np.float32,
    )
    scores = np.array([0.80, 0.75, 0.70, 0.90], dtype=np.float32)

    kept_b, kept_s = merge_detections(boxes, scores, iou_thresh=0.45, iomin_thresh=0.7, min_height=20.0)
    assert len(kept_b) == 2
    assert kept_s.tolist() == pytest.approx([0.80, 0.70])
    assert kept_b[0].tolist() == pytest.approx([100, 100, 220, 420])
    assert kept_b[1].tolist() == pytest.approx([300, 100, 340, 220])

    # Lower-confidence larger box does NOT suppress higher-confidence smaller box
    sub_b, _ = suppress_contained_boxes(
        np.array([[100, 100, 220, 420], [110, 105, 210, 240]], dtype=np.float32),
        np.array([0.50, 0.90], dtype=np.float32),
        iomin_thresh=0.7,
    )
    assert len(sub_b) == 2

    mh_b, _ = filter_min_height(np.array([[0, 0, 10, 19], [0, 0, 10, 20]], dtype=np.float32), np.array([0.9, 0.9]), 20)
    assert len(mh_b) == 1


def test_split_person_across_two_tiles_yields_one_box_and_auto_mode():
    class _FakeBoxes:
        def __init__(self, xyxy, conf) -> None:
            self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
            self.conf = torch.tensor(conf, dtype=torch.float32)

        def __len__(self) -> int:
            return len(self.xyxy)

    class _FakeModel:
        def __init__(self, full_xyxy, full_conf, tile_outputs) -> None:
            self.full_xyxy = full_xyxy
            self.full_conf = full_conf
            self.tile_outputs = tile_outputs
            self.calls: list[tuple[int, int]] = []

        def predict(self, source, **kwargs):
            if isinstance(source, list):
                self.calls.append((len(source), int(kwargs["imgsz"])))
                return [SimpleNamespace(boxes=_FakeBoxes(xy, cf)) for xy, cf in self.tile_outputs]
            self.calls.append((1, int(kwargs["imgsz"])))
            return [SimpleNamespace(boxes=_FakeBoxes(self.full_xyxy, self.full_conf))]

    # Frame 1600x900 -> 2 horizontal tiles: (0,0,960,900) and (640,0,1600,900)
    # Person sits at full-frame x=[930, 990], y=[200, 300] (height 100 <= 120):
    # - Tile 0 sees cut stub [930, 200, 959, 300] touching interior right border 960 -> dropped
    # - Tile 1 sees complete person [290, 200, 350, 300] (shifted -> [930, 200, 990, 300]) -> kept
    # - Full-frame sees partial upper half [935, 200, 985, 255] -> suppressed by IoMin inside complete box!
    fake_model = _FakeModel(
        full_xyxy=[[935, 200, 985, 255]],
        full_conf=[0.65],
        tile_outputs=[
            ([[930, 200, 959, 300]], [0.85]),
            ([[290, 200, 350, 300]], [0.80]),
        ],
    )
    tracker = PersonTracker.__new__(PersonTracker)
    tracker.model = fake_model
    tracker.conf = 0.2
    tracker.cls = 0
    tracker.imgsz = 1280
    tracker.tiling_mode = "on"
    tracker.tiling = True
    tracker.tile_size = 960
    tracker.tile_overlap = 0.2
    tracker.tile_nms_iou = 0.45
    tracker.tile_iomin_thresh = 0.7
    tracker.tile_border_margin = 2.0
    tracker.min_box_height = 20.0
    tracker.auto_median_height = 120.0
    tracker._byte_tracker = create_byte_tracker(0.2)

    frame = np.zeros((900, 1600, 3), dtype=np.uint8)
    tracks = tracker(frame)
    assert len(tracks) == 1
    assert tracks[0].box == (930, 200, 990, 300)
    assert fake_model.calls == [(1, 1280), (2, 960)]

    # Auto mode: skips tiling when median full-frame box height > 120 px
    assert not should_skip_tiling(np.array([[0, 0, 50, 100]], dtype=np.float32), 120.0)
    assert should_skip_tiling(np.array([[0, 0, 80, 180]], dtype=np.float32), 120.0)

    fake_large = _FakeModel(full_xyxy=[[100, 100, 200, 300]], full_conf=[0.9], tile_outputs=[])
    tracker_auto = PersonTracker.__new__(PersonTracker)
    tracker_auto.model = fake_large
    tracker_auto.conf = 0.2
    tracker_auto.cls = 0
    tracker_auto.imgsz = 1280
    tracker_auto.tiling_mode = "auto"
    tracker_auto.tiling = True
    tracker_auto.tile_size = 960
    tracker_auto.tile_overlap = 0.2
    tracker_auto.tile_nms_iou = 0.45
    tracker_auto.tile_iomin_thresh = 0.7
    tracker_auto.tile_border_margin = 2.0
    tracker_auto.min_box_height = 20.0
    tracker_auto.auto_median_height = 120.0
    tracker_auto._byte_tracker = create_byte_tracker(0.2)

    tracks_auto = tracker_auto(frame)
    assert len(tracks_auto) == 1
    assert fake_large.calls == [(1, 1280)]  # tile predict call skipped!


def test_merged_boxes_track_with_bytetrack_without_gpu():
    bt = create_byte_tracker(conf=0.2)
    b1 = np.array([[100, 200, 140, 300], [800, 300, 840, 400]], dtype=np.float32)
    s1 = np.array([0.8, 0.22], dtype=np.float32)
    t1 = tracks_from_byte_tracker(bt, b1, s1, cls_id=0)
    assert len(t1) == 2
    ids_frame1 = {t.id for t in t1}

    b2 = np.array([[104, 200, 144, 300], [804, 300, 844, 400]], dtype=np.float32)
    t2 = tracks_from_byte_tracker(bt, b2, s1, cls_id=0)
    assert len(t2) == 2
    assert {t.id for t in t2} == ids_frame1


def test_filter_valid_person_boxes_and_sahi_interval_diagnostics():
    # Valid upright small person (18x38), flat shoe/floor fragment (52x18 -> w/h=2.89 > 1.8), too thin (5x30), large crop (220x110)
    boxes = np.array([
        [100, 100, 118, 138],
        [50, 490, 102, 508],
        [200, 100, 205, 130],
        [300, 500, 520, 610],
    ], dtype=np.float32)
    scores = np.array([0.5, 0.2, 0.4, 0.85], dtype=np.float32)
    kept_b, kept_s = filter_valid_person_boxes(boxes, scores, min_height=14, min_width=8, max_aspect_ratio=1.8)
    assert len(kept_b) == 2
    assert np.allclose(kept_s, [0.5, 0.85])

    class _FakeBoxes:
        def __init__(self, xyxy, conf) -> None:
            self.xyxy = torch.tensor(xyxy, dtype=torch.float32)
            self.conf = torch.tensor(conf, dtype=torch.float32)

        def __len__(self) -> int:
            return len(self.xyxy)

    class _FakeModel:
        def __init__(self) -> None:
            self.calls: list[tuple[int, int]] = []

        def predict(self, source, **kwargs):
            if isinstance(source, list):
                self.calls.append((len(source), int(kwargs["imgsz"])))
                return [SimpleNamespace(boxes=_FakeBoxes([[20, 20, 45, 70]], [0.18])) for _ in source]
            self.calls.append((1, int(kwargs["imgsz"])))
            return [SimpleNamespace(boxes=_FakeBoxes([[100, 100, 125, 155]], [0.22]))]

    fake = _FakeModel()
    pt = PersonTracker.__new__(PersonTracker)
    pt.model = fake
    pt.conf = 0.16
    pt.iou = 0.55
    pt.cls = 0
    pt.imgsz = 1280
    pt.tiling_mode = "auto"
    pt.tiling = True
    pt.tile_size = 640
    pt.tile_overlap = 0.25
    pt.tile_nms_iou = 0.50
    pt.tile_iomin_thresh = 0.70
    pt.tile_border_margin = 2.0
    pt.sahi_interval = 3
    pt.min_box_height = 14.0
    pt.min_box_width = 8.0
    pt.max_box_aspect_ratio = 1.8
    pt.auto_median_height = 120.0
    pt.create_conf = 0.18
    pt.track_buffer = 45
    pt.track_match_thresh = 0.85
    pt._cycle_idx = 0
    pt._byte_tracker = create_byte_tracker(0.16, create_conf=0.18)

    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Cycle 0: runs SAHI tiles + full frame and captures low-conf (0.18-0.22) detections
    t_c0 = pt(frame)
    assert pt.last_diagnostics["sahi_active"] is True
    assert pt.last_diagnostics["raw_count"] >= 1
    assert pt.last_diagnostics["filtered_count"] >= 1
    assert len(t_c0) >= 1
    assert fake.calls[1][0] == 6  # 6 tiles on 1280x720 @ 640 overlap 0.25

    # Cycle 1 & 2: skips expensive tiles and uses full-frame 1280 only; Cycle 3 triggers SAHI again!
    pt(frame)
    assert pt.last_diagnostics["sahi_active"] is False
    pt(frame)
    assert pt.last_diagnostics["sahi_active"] is False
    pt(frame)
    assert pt.last_diagnostics["sahi_active"] is True
