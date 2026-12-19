import numpy as np
import pytest
import torch
from app.config import Config
from app.core.counting import (
    AutoCountBackend,
    CountBackend,
    DMCountBackend,
    TiledYoloBackend,
    YoloBackend,
    build_counting_backend,
    resize_preserving_sum,
    sum_density_by_zone,
    tile_and_stitch_density,
)
from app.core.dmcount_model import vgg19
from app.core.heatmap import Heatmap
from app.core.zones import ZoneMap


class _StubBackend(CountBackend):
    def __init__(self, counts: dict[str, float], density: np.ndarray | None = None) -> None:
        self._counts = counts
        self._density = density
        self.calls = 0

    def count_zones(self, frame, zone_map, tracks=None):
        self.calls += 1
        self.last_density = self._density
        return dict(self._counts)

    def density_map(self, frame):
        return self._density


def test_config_counting_defaults():
    cfg = Config()
    assert cfg.counting_backend == "yolo"
    assert cfg.density_every_n == 10


def test_sum_density_by_zone():
    zmap = ZoneMap({
        "A": [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)],
        "B": [(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)],
    })
    density = np.zeros((100, 200), dtype=np.float32)
    density[20:40, 20:40] = 25.0 / 400.0   # inside A (x < 100)
    density[50:70, 120:140] = 40.0 / 400.0  # inside B (x >= 100)

    counts = sum_density_by_zone(density, zmap)
    assert counts["A"] == pytest.approx(25.0, rel=1e-4)
    assert counts["B"] == pytest.approx(40.0, rel=1e-4)


def test_resize_preserving_sum_and_tile_stitching_2k():
    # Synthetic 2K frame (1080 x 2320) with uniform true density 0.01 people/pixel
    frame = np.zeros((1080, 2320, 3), dtype=np.uint8)
    density_per_px = 0.01

    def fake_infer_tile(crop: np.ndarray) -> np.ndarray:
        th, tw = crop.shape[:2]
        oh, ow = max(1, th // 8), max(1, tw // 8)
        tile_total = th * tw * density_per_px
        return np.full((oh, ow), tile_total / (oh * ow), dtype=np.float32)

    stitched = tile_and_stitch_density(frame, fake_infer_tile, tile_size=640, overlap=0.2)
    assert stitched.shape == (1080, 2320)
    assert stitched.dtype == np.float32
    expected_total = 1080 * 2320 * density_per_px
    assert float(stitched.sum()) == pytest.approx(expected_total, rel=1e-3)

    resized = resize_preserving_sum(np.full((10, 10), 2.0, dtype=np.float32), 80, 80)
    assert resized.shape == (80, 80)
    assert float(resized.sum()) == pytest.approx(200.0, rel=1e-5)


def test_dmcount_backend_caching_and_heatmap_without_weights(tmp_path):
    class _TinyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def forward(self, x: torch.Tensor):
            self.calls += 1
            b, _, h, w = x.shape
            mu = torch.ones((b, 1, max(1, h // 8), max(1, w // 8)), dtype=torch.float32)
            return mu, mu / mu.sum()

    # Verify real vgg19() constructs cleanly without downloading weights
    net = vgg19(weights_path=None, device=torch.device("cpu"))
    assert hasattr(net, "density_layer")

    tiny = _TinyModel()
    dm = DMCountBackend(
        weights_path=tmp_path / "unused.pth",
        every_n_frames=3,
        tile_size=640,
        tile_overlap=0.2,
        model=tiny,
        device=torch.device("cpu"),
    )
    zmap = ZoneMap({"A": [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]})
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    c0 = dm.count_zones(frame, zmap)  # frame 0 -> runs
    assert tiny.calls == 1
    c1 = dm.count_zones(frame, zmap)  # frame 1 -> cached
    c2 = dm.count_zones(frame, zmap)  # frame 2 -> cached
    assert tiny.calls == 1
    assert c1 == c0 and c2 == c0

    c3 = dm.count_zones(frame, zmap)  # frame 3 -> refreshes
    assert tiny.calls == 2
    assert c3["A"] > 0.0

    hm = Heatmap()
    out = hm.overlay(frame, density_map=dm.last_density)
    assert out.shape == frame.shape
    assert out.dtype == np.uint8
    assert np.any(out != frame)


def test_auto_backend_switches_above_threshold_and_factory():
    zmap = ZoneMap({"A": [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]})
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    dmap = np.full((100, 100), 0.01, dtype=np.float32)

    low_yolo = _StubBackend({"A": 12.0})
    dm_stub = _StubBackend({"A": 95.0}, density=dmap)
    auto_low = AutoCountBackend(yolo=low_yolo, dmcount=dm_stub, threshold=20.0)
    assert auto_low.count_zones(frame, zmap) == {"A": 12.0}
    assert dm_stub.calls == 0
    assert auto_low.density_map(frame) is None

    high_yolo = _StubBackend({"A": 25.0})
    auto_high = AutoCountBackend(yolo=high_yolo, dmcount=dm_stub, threshold=20.0)
    assert auto_high.count_zones(frame, zmap) == {"A": 95.0}
    assert dm_stub.calls == 1
    assert auto_high.density_map(frame) is dmap

    # Factory checks with dummy tracker (avoids loading YOLO weights)
    dummy_tracker = object()
    assert isinstance(build_counting_backend("yolo", tracker=dummy_tracker), YoloBackend)
    assert isinstance(build_counting_backend("tiled", tracker=dummy_tracker), TiledYoloBackend)
    auto_built = build_counting_backend("auto", tracker=dummy_tracker, weights_path="models/missing.pth")
    assert isinstance(auto_built, AutoCountBackend)
    assert auto_built.dmcount is None

    with pytest.raises(FileNotFoundError):
        build_counting_backend("dmcount", weights_path="models/missing.pth")

    with pytest.raises(ValueError):
        build_counting_backend("unknown")


def test_eval_counts_evaluate_and_save_csv(tmp_path):
    import cv2
    from scripts.eval_counts import evaluate, save_results_csv

    video_path = tmp_path / "tiny.avi"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (64, 48))
    for _ in range(3):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()

    gt_csv = tmp_path / "gt.csv"
    gt_csv.write_text("frame_index,zone,manual_count\n0,A,10\n2,A,12\n", encoding="utf-8")

    zmap = ZoneMap({"A": [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]})
    backends = {
        "yolo": _StubBackend({"A": 8.0}),    # errors: |8-10|=2, |8-12|=4 -> MAE 3.0
        "tiled": _StubBackend({"A": 11.0}),  # errors: |11-10|=1, |11-12|=1 -> MAE 1.0
    }
    results, maes = evaluate(video_path, gt_csv, backends, zmap)
    assert len(results) == 2
    assert maes["yolo"] == pytest.approx(3.0)
    assert maes["tiled"] == pytest.approx(1.0)

    out_csv = tmp_path / "count_results.csv"
    save_results_csv(out_csv, results, maes, ["yolo", "tiled"])
    text = out_csv.read_text(encoding="utf-8")
    assert "frame_index,zone,manual_count,yolo,tiled" in text
    assert "MAE,,3.00,1.00" in text or "MAE,,,3.00,1.00" in text


def test_build_counting_backend_matches_pipeline_kwargs_with_stub_models(monkeypatch, tmp_path):
    import ultralytics
    import app.core.dmcount_model as dm_mod
    from app.pipeline import counting_backend_kwargs

    class _StubYolo:
        def __init__(self, path: str) -> None:
            self.path = path

    monkeypatch.setattr(ultralytics, "YOLO", _StubYolo)
    monkeypatch.setattr(
        dm_mod,
        "vgg19",
        lambda weights_path=None, device=None: torch.nn.Identity(),
    )

    weights_file = tmp_path / "dmcount.pth"
    weights_file.write_bytes(b"stub")

    kwargs = counting_backend_kwargs(tracker=None)
    kwargs["weights_path"] = str(weights_file)

    yolo_b = build_counting_backend("yolo", **kwargs)
    assert isinstance(yolo_b, YoloBackend)
    assert yolo_b.tracker.create_conf == kwargs["create_conf"]
    assert yolo_b.min_hits == kwargs["min_hits"]
    assert yolo_b.max_box_age_ms == kwargs["max_box_age_ms"]

    tiled_b = build_counting_backend("tiled", **kwargs)
    assert isinstance(tiled_b, TiledYoloBackend)
    assert tiled_b.tracker.create_conf == kwargs["create_conf"]

    dm_b = build_counting_backend("dmcount", **kwargs)
    assert isinstance(dm_b, DMCountBackend)
    assert dm_b.min_hits == kwargs["min_hits"]
    assert dm_b.max_box_age_ms == kwargs["max_box_age_ms"]

    auto_b = build_counting_backend("auto", **kwargs)
    assert isinstance(auto_b, AutoCountBackend)
    assert isinstance(auto_b.yolo, YoloBackend)
    assert isinstance(auto_b.dmcount, DMCountBackend)
