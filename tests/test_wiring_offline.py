import ast
import inspect
import json
from pathlib import Path
import cv2
import numpy as np
from fastapi.testclient import TestClient
from app.config import CONFIG, Config
from app.core.behaviour import BehaviourAnalyzer
from app.core.counting import DMCountBackend, TiledYoloBackend, YoloBackend, build_counting_backend
from app.core.detector import PersonTracker, Track
from app.core.draw import annotate_frame
from app.core.flow import OpticalFlowAnalyzer
from app.core.heatmap import Heatmap
from app.core.risk import RiskScorer
from app.main import app
from app.pipeline import counting_backend_kwargs, run, run_offline


def test_all_config_keys_referenced_in_pipeline_exist_on_config():
    src = Path("app/pipeline.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    cfg = Config()
    referenced = {
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "CONFIG"
    }
    assert len(referenced) > 10
    missing = sorted(attr for attr in referenced if not hasattr(cfg, attr))
    assert missing == [], f"pipeline.py references missing Config keys: {missing}"


def test_pipeline_and_backend_signatures_match():
    kwargs = counting_backend_kwargs(tracker=None)
    sig_build = inspect.signature(build_counting_backend).parameters
    for k in kwargs:
        assert k in sig_build, f"Missing {k} in build_counting_backend"

    for cls in (YoloBackend, TiledYoloBackend):
        sig_cls = inspect.signature(cls.__init__).parameters
        assert "create_conf" in sig_cls
        assert "min_hits" in sig_cls
        assert "max_box_age_ms" in sig_cls

    sig_dm = inspect.signature(DMCountBackend.__init__).parameters
    for k in ("create_conf", "min_hits", "max_box_age_ms"):
        assert k in sig_dm

    sig_pt = inspect.signature(PersonTracker.__init__).parameters
    for k in (
        "imgsz", "tiling", "tile_size", "tile_overlap", "tile_nms_iou",
        "tile_iomin_thresh", "tile_border_margin", "min_box_height",
        "auto_median_height", "create_conf",
    ):
        assert k in sig_pt

    assert "counts" in inspect.signature(annotate_frame).parameters
    assert "interval_s" in inspect.signature(OpticalFlowAnalyzer.__init__).parameters
    assert "min_age_frames" in inspect.signature(BehaviourAnalyzer.__init__).parameters
    assert "zone_limits" in inspect.signature(RiskScorer.__init__).parameters
    assert "decay" in inspect.signature(Heatmap.__init__).parameters
    assert "loop_video" in inspect.signature(run).parameters
    assert "out" in inspect.signature(run_offline).parameters


def test_offline_mode_writes_mp4_and_json_and_replay_api_serves_them(monkeypatch, tmp_path):
    src_video = tmp_path / "input.avi"
    writer = cv2.VideoWriter(str(src_video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
    for i in range(6):
        frame = np.full((120, 160, 3), 20 + i * 10, dtype=np.uint8)
        writer.write(frame)
    writer.release()

    class _StubTracker:
        def reset(self):
            pass

        def __call__(self, frame):
            return [Track(1, 40.0, 80.0, (30, 40, 50, 80), conf=0.9)]

    class _StubCounter:
        last_density = None

        def count_zones(self, frame, zone_map, tracks=None):
            return {z: 1.0 for z in zone_map.zones}

    monkeypatch.setattr(CONFIG, "replays_dir", str(tmp_path / "replays"))
    out_base = tmp_path / "replays" / "clip1"
    mp4_path, json_path = run_offline(
        src_video,
        out=out_base,
        tiling="off",
        counting_backend="yolo",
        tracker=_StubTracker(),
        counter=_StubCounter(),
    )

    assert mp4_path.is_file() and mp4_path.stat().st_size > 0
    assert json_path.is_file()

    cap = cv2.VideoCapture(str(mp4_path))
    assert cap.isOpened()
    read_frames = 0
    while cap.read()[0]:
        read_frames += 1
    cap.release()
    assert read_frames == 6

    meta = json.loads(json_path.read_text(encoding="utf-8"))
    assert meta["name"] == "clip1"
    assert len(meta["frames"]) == 6
    assert "zones" in meta["frames"][0]
    assert "time_s" in meta["frames"][1]

    client = TestClient(app)
    r_list = client.get("/api/replays")
    assert r_list.status_code == 200
    replays = r_list.json()["replays"]
    assert len(replays) == 1
    assert replays[0]["name"] == "clip1"

    r_vid = client.get("/api/replays/clip1/video")
    assert r_vid.status_code == 200
    assert "video/mp4" in r_vid.headers["content-type"]

    r_data = client.get("/api/replays/clip1/data")
    assert r_data.status_code == 200
    assert r_data.json()["name"] == "clip1"

    assert client.get("/api/replays/missing/video").status_code == 404
    assert client.get("/api/replays/..bad/video").status_code == 400
