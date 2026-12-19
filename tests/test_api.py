import asyncio
import cv2
import numpy as np
from fastapi.testclient import TestClient
from app.api.routes import _mjpeg_frames, stream
from app.core.detector import Track
from app.core.models import Alert, Risk
from app.main import app
from app.state import FrameRenderData, STATE


def test_state_telemetry_and_alert_endpoints():
    client = TestClient(app)
    with STATE.lock:
        STATE.fps = 14.8
        STATE.video_fps = 29.9
        STATE.detection_fps = 9.8
        STATE.inference_ms = 23.4
        STATE.stage_ms = {"detect": 23.4, "flow": 3.1, "heatmap": 1.2, "draw": 0.9, "encode": 2.4}
        STATE.backend = "tiled"
        STATE.zone_limit = 15

    img = np.zeros((32, 48, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    STATE.push_alert(Alert("overcrowding", "A", "Test alert", Risk.HIGH, count=18, limit=15, frame_jpg=buf.tobytes()))
    res = client.get("/api/state")
    assert res.status_code == 200
    data = res.json()
    assert data["fps"] == 14.8
    assert data["video_fps"] == 29.9
    assert data["detection_fps"] == 9.8
    assert data["inference_ms"] == 23.4
    assert data["stage_ms"]["detect"] == 23.4
    assert data["backend"] == "tiled"
    assert data["zone_limit"] == 15
    assert len(data["alerts"]) >= 1
    alert = data["alerts"][-1]
    alert_id = alert["id"]
    assert alert["count"] == 18
    assert alert["limit"] == 15
    assert alert["has_frame"] is True

    thumb = client.get(f"/api/alerts/{alert_id}/frame")
    assert thumb.status_code == 200
    assert thumb.headers["content-type"] == "image/jpeg"
    assert thumb.content.startswith(b"\xff\xd8")
    assert client.get("/api/alerts/999999/frame").status_code == 404

    res2 = client.post(f"/api/alerts/{alert_id}/confirmed")
    assert res2.status_code == 200
    assert res2.json() == {"ok": True}

    after = client.get("/api/state").json()
    matched = [a for a in after["alerts"] if a["id"] == alert_id][0]
    assert matched["status"] == "confirmed"


def test_zones_crud_endpoints_and_hot_reload(tmp_path):
    client = TestClient(app)
    orig_path = STATE.zones_path
    orig_specs = dict(STATE.zone_specs)
    orig_ver = STATE.zones_version
    try:
        STATE.zones_path = tmp_path / "zones.json"
        res_get = client.get("/api/zones")
        assert res_get.status_code == 200
        assert len(res_get.json()["zones"]) >= 1

        res_bad = client.post("/api/zones", json={
            "name": "Bad",
            "polygon": [[0.0, 0.0], [1.5, 0.0], [0.5, 0.5]],
            "limit": 5,
        })
        assert res_bad.status_code == 400

        res_add = client.post("/api/zones", json={
            "name": "C",
            "polygon": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4]],
            "limit": 8,
            "area_sqm": 12.0,
        })
        assert res_add.status_code == 201
        assert res_add.json()["zone"]["area_sqm"] == 12.0
        assert STATE.zones_version > orig_ver

        res_put = client.put("/api/zones/C", json={"limit": 24, "area_sqm": 16.0})
        assert res_put.status_code == 200
        assert res_put.json()["zone"]["limit"] == 24
        assert res_put.json()["zone"]["area_sqm"] == 16.0
        assert client.put("/api/zones/Missing", json={"limit": 10}).status_code == 404

        res_dup = client.post("/api/zones", json={
            "name": "C",
            "polygon": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4]],
            "limit": 8,
        })
        assert res_dup.status_code == 400

        res_del = client.delete("/api/zones/C")
        assert res_del.status_code == 200
        assert client.delete("/api/zones/C").status_code == 404
    finally:
        STATE.zones_path = orig_path
        STATE.zone_specs = orig_specs
        STATE.zones_version = orig_ver


def test_dashboard_static_assets_served():
    client = TestClient(app)
    for path in ("/", "/style.css", "/app.js"):
        res = client.get(path)
        assert res.status_code == 200


def test_stream_mjpeg_emits_jpeg_frame_and_custom_overlays():
    raw = np.zeros((80, 120, 3), dtype=np.uint8)
    heat = np.full((80, 120, 3), 180, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", heat)
    assert ok

    rd = FrameRenderData(
        raw_frame=raw,
        heat_frame=heat,
        zones_cfg={"A": [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]},
        counts={"A": 1.0},
        tracks=[Track(id=1, cx=60.0, cy=60.0, box=(45, 20, 75, 60))],
        risks={"A": "low"},
        jpeg_quality=80,
    )
    STATE.set_frame(buf.tobytes(), render_data=rd)

    async def _check() -> None:
        resp = await stream(heatmap=False, boxes=True, zones=False)
        assert resp.media_type == "multipart/x-mixed-replace; boundary=frame"

        gen_default = _mjpeg_frames(heatmap=True, boxes=True, zones=True)
        gen_no_heat = _mjpeg_frames(heatmap=False, boxes=False, zones=False)
        try:
            chunk_default = await anext(gen_default)
            chunk_raw = await anext(gen_no_heat)
            assert b"--frame" in chunk_default
            assert b"\xff\xd8" in chunk_default and b"\xff\xd9" in chunk_default
            assert b"\xff\xd8" in chunk_raw and b"\xff\xd9" in chunk_raw
            assert chunk_default != chunk_raw
        finally:
            await gen_default.aclose()
            await gen_no_heat.aclose()

    asyncio.run(_check())


def test_stream_pause_resume_and_gpu_telemetry_in_state():
    from app.core.gpu import get_gpu_stats, resolve_device

    assert resolve_device("cpu") == "cpu"
    stats = get_gpu_stats("cpu")
    assert stats["device"] == "cpu"
    assert stats["using_gpu"] is False

    client = TestClient(app)
    try:
        res_p = client.post("/api/stream/pause")
        assert res_p.status_code == 200
        assert res_p.json()["paused"] is True

        st1 = client.get("/api/state").json()
        assert st1["paused"] is True
        assert "gpu" in st1 and "device" in st1["gpu"]

        res_t = client.post("/api/stream/toggle")
        assert res_t.status_code == 200
        assert res_t.json()["paused"] is False

        res_r = client.post("/api/stream/resume")
        assert res_r.status_code == 200
        assert res_r.json()["paused"] is False
    finally:
        STATE.set_paused(False)


def test_config_update_and_incident_statuses(tmp_path):
    from app.config import CONFIG
    from app.core.storage import CrowdDatabase

    client = TestClient(app)
    orig_norm = CONFIG.risk_normal_max_pct
    orig_alerts = list(STATE.alerts)
    orig_db = STATE.db
    test_db = CrowdDatabase(tmp_path / "test_incidents.db")
    try:
        STATE.db = test_db
        STATE.alerts = []
        r_get = client.get("/api/config")
        assert r_get.status_code == 200
        assert "risk_normal_max_pct" in r_get.json()

        r_bad = client.put("/api/config", json={"risk_normal_max_pct": 80.0, "risk_low_max_pct": 50.0})
        assert r_bad.status_code == 400

        r_ok = client.put("/api/config", json={"risk_normal_max_pct": 38.0})
        assert r_ok.status_code == 200
        assert r_ok.json()["risk_normal_max_pct"] == 38.0

        STATE.push_system_alert("Cam01", "Camera feed paused by test", Risk.MODERATE)
        STATE.push_system_alert("Cam01", "Camera feed paused by test", Risk.MODERATE)  # deduplicated
        sys_alerts = [a for a in STATE.alerts if a.kind == "system" and a.zone == "Cam01"]
        assert len(sys_alerts) == 1
        aid = sys_alerts[0].id
        assert client.post(f"/api/alerts/{aid}/acknowledged").status_code == 200
        assert client.post(f"/api/alerts/{aid}/resolved").status_code == 200
        assert sys_alerts[0].status == "resolved"
    finally:
        test_db.close()
        CONFIG.risk_normal_max_pct = orig_norm
        STATE.alerts = orig_alerts
        STATE.db = orig_db


def test_calibration_analytics_cameras_and_video_upload(tmp_path, monkeypatch):
    from app.config import CONFIG

    client = TestClient(app)
    orig_cal = STATE.calibration
    orig_cal_path = STATE.calibration_path
    try:
        STATE.calibration_path = tmp_path / "cal.json"
        r_cal = client.put("/api/calibration", json={
            "mode": "homography",
            "image_points": [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]],
            "width_m": 12.0,
            "height_m": 8.0,
        })
        assert r_cal.status_code == 200
        assert r_cal.json()["is_calibrated"] is True
        assert client.get("/api/calibration").json()["width_m"] == 12.0

        r_an = client.get("/api/analytics?window_s=3600")
        assert r_an.status_code == 200
        assert "samples" in r_an.json() and "baselines" in r_an.json()

        r_cam = client.get("/api/cameras")
        assert r_cam.status_code == 200 and len(r_cam.json()["sources"]) >= 1

        monkeypatch.setattr(CONFIG, "uploads_dir", str(tmp_path / "uploads"))
        r_up = client.post(
            "/api/videos/upload?filename=test_clip.mp4&activate=false",
            content=b"ftypmp42_dummy_video_bytes",
        )
        assert r_up.status_code == 200
        assert r_up.json()["filename"] == "test_clip.mp4"
        assert (tmp_path / "uploads" / "test_clip.mp4").is_file()
    finally:
        STATE.calibration = orig_cal
        STATE.calibration_path = orig_cal_path


def test_diagnostics_state_and_stream_overlay():
    from app.api.routes import _render_custom_jpeg

    client = TestClient(app)
    with STATE.lock:
        STATE.diagnostics = {
            "raw_count": 48,
            "filtered_count": 44,
            "active_track_ids": [1, 2, 3],
            "lost_track_count": 2,
            "inference_res": "1280+6x640",
            "sahi_active": True,
            "tile_count": 6,
            "tiling_mode": "auto",
            "detect_ms": 38.4,
            "mean_raw_conf": 0.42,
        }
    st = client.get("/api/state")
    assert st.status_code == 200
    dg = st.json()["diagnostics"]
    assert dg["raw_count"] == 48
    assert dg["filtered_count"] == 44
    assert dg["sahi_active"] is True
    assert dg["inference_res"] == "1280+6x640"

    blank = np.zeros((180, 320, 3), dtype=np.uint8)
    rd = FrameRenderData(
        raw_frame=blank,
        heat_frame=blank,
        zones_cfg={"A": [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]},
        counts={"A": 1.0},
        tracks=[Track(id=7, cx=120.0, cy=150.0, box=(100, 80, 140, 150), conf=0.68)],
        risks={"A": "normal"},
        jpeg_quality=75,
        raw_boxes=[[100.0, 80.0, 140.0, 150.0], [200.0, 20.0, 220.0, 60.0]],
        raw_scores=[0.68, 0.19],
    )
    jpg_diag = _render_custom_jpeg(rd, show_heatmap=False, show_boxes=True, show_zones=True, show_flow=False, show_debug=True)
    assert jpg_diag is not None and jpg_diag.startswith(b"\xff\xd8")
    jpg_conf_only = _render_custom_jpeg(
        rd, show_heatmap=False, show_boxes=True, show_zones=False, show_flow=False, show_debug=False, show_ids=False, show_conf=True
    )
    assert jpg_conf_only is not None and jpg_conf_only.startswith(b"\xff\xd8")


def _write_test_clip(path, width: int, height: int, frames: int = 8) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (width, height))
    assert writer.isOpened()
    for idx in range(frames):
        img = np.full((height, width, 3), 30 + idx * 15, dtype=np.uint8)
        cv2.putText(img, f"{width}x{height} #{idx}", (12, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
        writer.write(img)
    writer.release()


def test_camera_switch_probe_validation_and_error_responses(tmp_path):
    from app.pipeline import probe_video_source

    clip_ok = tmp_path / "clip_a.avi"
    _write_test_clip(clip_ok, 320, 240)
    bad_mov = tmp_path / "corrupt.mov"
    bad_mov.write_bytes(b"not_a_real_mov_stream_bytes")

    ok_flag, det_ok = probe_video_source(str(clip_ok))
    assert ok_flag is True
    assert det_ok["opened"] is True
    assert det_ok["first_frame_ok"] is True
    assert det_ok["width"] == 320
    assert det_ok["height"] == 240

    bad_flag, det_bad = probe_video_source(str(bad_mov))
    assert bad_flag is False
    assert det_bad["error"]

    client = TestClient(app)
    res_missing = client.post("/api/cameras/switch", json={"source": str(tmp_path / "missing.mp4")})
    assert res_missing.status_code == 404

    res_corrupt = client.post("/api/cameras/switch", json={"source": str(bad_mov)})
    assert res_corrupt.status_code == 422
    assert "decode" in res_corrupt.json()["detail"].lower() or "open" in res_corrupt.json()["detail"].lower()

    res_valid = client.post("/api/cameras/switch", json={"source": str(clip_ok)})
    assert res_valid.status_code == 200
    body = res_valid.json()
    assert body["ok"] is True
    assert body["width"] == 320
    assert body["height"] == 240
    assert body["seq"] >= 1


def test_pipeline_switches_resolutions_while_paused_and_recovers_from_bad_source(tmp_path, monkeypatch):
    import threading
    import time
    from app import pipeline

    clip_a = tmp_path / "clip_320.avi"
    clip_b = tmp_path / "clip_640.avi"
    bad_clip = tmp_path / "broken.avi"
    _write_test_clip(clip_a, 320, 240)
    _write_test_clip(clip_b, 640, 480)
    bad_clip.write_bytes(b"corrupt")

    class _StubTracker:
        last_diagnostics = {"raw_count": 0, "raw_boxes": [], "raw_scores": [], "filtered_count": 0, "active_track_ids": [], "lost_track_count": 0, "inference_res": "stub", "sahi_active": False, "tile_count": 0, "tiling_mode": "off", "detect_ms": 0.1}
        def reset(self): pass
        def __call__(self, frame): return []

    monkeypatch.setattr(pipeline, "_build_tracker", lambda *a, **k: _StubTracker())

    orig_seq = STATE.source_seq
    orig_req = STATE.requested_source
    orig_paused = STATE.paused
    try:
        t = threading.Thread(target=pipeline.run, kwargs={"source": str(clip_a), "demo": False, "show": False, "loop_video": True}, daemon=True)
        t.start()
        deadline = time.time() + 5.0
        while time.time() < deadline and STATE.camera_source != "clip_320.avi":
            time.sleep(0.05)
        assert STATE.camera_source == "clip_320.avi"

        # Wait for frame_seq to advance on clip_a, then pause and switch to clip_b (different resolution)
        fseq_before = STATE.frame_seq
        while time.time() < deadline and STATE.frame_seq <= fseq_before:
            time.sleep(0.05)
        STATE.set_paused(True)
        req_b = STATE.request_source(str(clip_b))
        deadline = time.time() + 5.0
        while time.time() < deadline and STATE.active_source_seq < req_b:
            time.sleep(0.05)
        assert STATE.active_source_seq >= req_b
        assert STATE.camera_source == "clip_640.avi"
        assert STATE.paused is False
        assert STATE.frame_jpg is not None and STATE.frame_jpg.startswith(b"\xff\xd8")

        # Switching to an invalid clip inside worker sets source_error cleanly without killing worker thread
        req_bad = STATE.request_source(str(bad_clip))
        deadline = time.time() + 5.0
        while time.time() < deadline and STATE.active_source_seq < req_bad:
            time.sleep(0.05)
        assert STATE.source_error is not None
        assert STATE.worker_active is True

        # Recover cleanly by switching back to clip_a
        req_rec = STATE.request_source(str(clip_a))
        deadline = time.time() + 5.0
        while time.time() < deadline and (STATE.active_source_seq < req_rec or STATE.source_error is not None):
            time.sleep(0.05)
        assert STATE.camera_source == "clip_320.avi"
        assert STATE.source_error is None
        assert STATE.stream_status == "live"
    finally:
        STATE.paused = orig_paused
        STATE.requested_source = orig_req
        STATE.source_seq = orig_seq
