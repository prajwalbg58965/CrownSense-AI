import asyncio
from collections.abc import AsyncIterator
import json
import logging
from pathlib import Path
import re
import time
import cv2
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel
from app.config import CONFIG
from app.core.detector import downscale_frame
from app.core.draw import draw_flow_arrows, draw_raw_detections, draw_tracks, draw_zones
from app.state import FrameRenderData, STATE

router = APIRouter(prefix="/api")
logger = logging.getLogger("crowd_sense.api")

_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class ZoneCreate(BaseModel):
    name: str
    polygon: list[list[float]]
    limit: int | None = None
    area_sqm: float | None = None


class ZoneUpdate(BaseModel):
    polygon: list[list[float]] | None = None
    limit: int | None = None
    area_sqm: float | None = None
    clear_area_sqm: bool = False


class CameraSwitch(BaseModel):
    source: str


class ConfigUpdate(BaseModel):
    risk_normal_max_pct: float | None = None
    risk_low_max_pct: float | None = None
    risk_medium_max_pct: float | None = None
    risk_high_max_pct: float | None = None
    risk_hysteresis_pct: float | None = None
    risk_confirm_frames: int | None = None
    risk_deescalate_frames: int | None = None
    abnormal_min_count: int | None = None
    alert_cooldown_s: float | None = None
    detect_every_n: int | None = None
    conf: float | None = None
    estimated_people_per_100k_px: float | None = None
    estimated_people_per_sqm: float | None = None
    auto_moderate_sqm: float | None = None
    auto_high_sqm: float | None = None
    auto_critical_sqm: float | None = None
    auto_min_persist_s: float | None = None
    auto_deescalate_s: float | None = None
    notifications_sound: bool | None = None
    notifications_min_severity: str | None = None


@router.get("/state")
def state() -> dict:
    return STATE.snapshot()


@router.get("/config")
def get_config() -> dict:
    return {
        "device": CONFIG.device,
        "model_path": CONFIG.model_path,
        "counting_backend": CONFIG.counting_backend,
        "imgsz": CONFIG.imgsz,
        "conf": CONFIG.conf,
        "detect_every_n": CONFIG.detect_every_n,
        "processing_width": CONFIG.processing_width,
        "stream_width": CONFIG.stream_width,
        "risk_normal_max_pct": CONFIG.risk_normal_max_pct,
        "risk_low_max_pct": CONFIG.risk_low_max_pct,
        "risk_medium_max_pct": CONFIG.risk_medium_max_pct,
        "risk_high_max_pct": CONFIG.risk_high_max_pct,
        "risk_hysteresis_pct": CONFIG.risk_hysteresis_pct,
        "risk_confirm_frames": CONFIG.risk_confirm_frames,
        "risk_deescalate_frames": CONFIG.risk_deescalate_frames,
        "abnormal_min_count": CONFIG.abnormal_min_count,
        "alert_cooldown_s": CONFIG.alert_cooldown_s,
        "estimated_people_per_100k_px": CONFIG.estimated_people_per_100k_px,
        "estimated_people_per_sqm": CONFIG.estimated_people_per_sqm,
        "auto_moderate_sqm": CONFIG.auto_moderate_sqm,
        "auto_high_sqm": CONFIG.auto_high_sqm,
        "auto_critical_sqm": CONFIG.auto_critical_sqm,
        "auto_min_persist_s": CONFIG.auto_min_persist_s,
        "auto_deescalate_s": CONFIG.auto_deescalate_s,
        "notifications_sound": CONFIG.notifications_sound,
        "notifications_min_severity": CONFIG.notifications_min_severity,
    }


@router.put("/config")
def update_config(payload: ConfigUpdate) -> dict:
    n_max = payload.risk_normal_max_pct if payload.risk_normal_max_pct is not None else CONFIG.risk_normal_max_pct
    l_max = payload.risk_low_max_pct if payload.risk_low_max_pct is not None else CONFIG.risk_low_max_pct
    m_max = payload.risk_medium_max_pct if payload.risk_medium_max_pct is not None else CONFIG.risk_medium_max_pct
    h_max = payload.risk_high_max_pct if payload.risk_high_max_pct is not None else CONFIG.risk_high_max_pct
    if not (5.0 <= n_max < l_max < m_max < h_max <= 150.0):
        raise HTTPException(status_code=400, detail="Risk thresholds must strictly increase between 5% and 150%.")

    hyst = payload.risk_hysteresis_pct if payload.risk_hysteresis_pct is not None else CONFIG.risk_hysteresis_pct
    if not (0.0 <= hyst <= 20.0):
        raise HTTPException(status_code=400, detail="Hysteresis % must be between 0 and 20.")

    c_frames = payload.risk_confirm_frames if payload.risk_confirm_frames is not None else CONFIG.risk_confirm_frames
    d_frames = payload.risk_deescalate_frames if payload.risk_deescalate_frames is not None else CONFIG.risk_deescalate_frames
    if c_frames < 1 or d_frames < 1:
        raise HTTPException(status_code=400, detail="Confirmation and de-escalation frame counts must be >= 1.")

    CONFIG.risk_normal_max_pct = float(n_max)
    CONFIG.risk_low_max_pct = float(l_max)
    CONFIG.risk_medium_max_pct = float(m_max)
    CONFIG.risk_high_max_pct = float(h_max)
    CONFIG.risk_hysteresis_pct = float(hyst)
    CONFIG.risk_confirm_frames = int(c_frames)
    CONFIG.risk_deescalate_frames = int(d_frames)

    if payload.abnormal_min_count is not None:
        CONFIG.abnormal_min_count = max(1, int(payload.abnormal_min_count))
    if payload.alert_cooldown_s is not None:
        CONFIG.alert_cooldown_s = max(0.0, float(payload.alert_cooldown_s))
    if payload.detect_every_n is not None:
        CONFIG.detect_every_n = max(1, int(payload.detect_every_n))
    if payload.conf is not None:
        if not (0.05 <= float(payload.conf) <= 0.95):
            raise HTTPException(status_code=400, detail="Confidence threshold must be in 0.05..0.95.")
        CONFIG.conf = float(payload.conf)
    if payload.estimated_people_per_100k_px is not None:
        CONFIG.estimated_people_per_100k_px = max(1.0, float(payload.estimated_people_per_100k_px))
    if payload.estimated_people_per_sqm is not None:
        CONFIG.estimated_people_per_sqm = max(0.2, float(payload.estimated_people_per_sqm))
    if payload.auto_moderate_sqm is not None:
        CONFIG.auto_moderate_sqm = max(0.1, float(payload.auto_moderate_sqm))
    if payload.auto_high_sqm is not None:
        CONFIG.auto_high_sqm = max(CONFIG.auto_moderate_sqm + 0.1, float(payload.auto_high_sqm))
    if payload.auto_critical_sqm is not None:
        CONFIG.auto_critical_sqm = max(CONFIG.auto_high_sqm + 0.1, float(payload.auto_critical_sqm))
    if payload.auto_min_persist_s is not None:
        CONFIG.auto_min_persist_s = max(0.0, float(payload.auto_min_persist_s))
    if payload.auto_deescalate_s is not None:
        CONFIG.auto_deescalate_s = max(0.0, float(payload.auto_deescalate_s))
    if payload.notifications_sound is not None:
        CONFIG.notifications_sound = bool(payload.notifications_sound)
    if payload.notifications_min_severity is not None:
        CONFIG.notifications_min_severity = str(payload.notifications_min_severity).lower()

    STATE.bump_config_version()
    return get_config()


@router.get("/calibration")
def get_calibration() -> dict:
    prof, _ = STATE.get_calibration_snapshot()
    return prof.to_dict()


@router.put("/calibration")
async def update_calibration(request: Request) -> dict:
    try:
        payload = await request.json()
        return STATE.set_calibration(payload)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/analytics")
def get_analytics(window_s: float = Query(3600.0, ge=0.0)) -> dict:
    since = (time.time() - window_s) if window_s > 0 else 0.0
    samples = STATE.db.query_telemetry(since_ts=since, limit=1500)
    with STATE.lock:
        src = STATE.camera_source
    baselines = STATE.db.load_baselines(src) if src else {}
    return {
        "samples": samples,
        "baselines": {
            z: {
                "samples": b.samples,
                "pop_ema": round(b.pop_ema, 2),
                "speed_ema": round(b.speed_ema, 2),
                "hourly_peaks": b.hourly_peaks or {},
            }
            for z, b in baselines.items()
        },
    }


@router.get("/cameras")
def list_cameras() -> dict:
    sources: list[dict] = [{"id": "0", "label": "Primary Webcam (0)", "type": "camera", "source": "0"}]
    for folder, kind in ((CONFIG.videos_dir, "video"), (CONFIG.uploads_dir, "upload")):
        p = Path(folder)
        if p.is_dir():
            for vid in sorted(p.iterdir()):
                if vid.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
                    rel = str(vid).replace("\\", "/")
                    sources.append({
                        "id": rel,
                        "label": vid.name,
                        "type": kind,
                        "source": rel,
                    })
    with STATE.lock:
        active = STATE.camera_source
    return {"active": active, "sources": sources}


@router.post("/cameras/switch")
def switch_camera(payload: CameraSwitch) -> dict:
    from app.pipeline import probe_video_source

    src = payload.source.strip()
    if not src:
        raise HTTPException(status_code=400, detail="Source must not be empty.")
    is_live = src.isdigit() or src.startswith(("rtsp://", "rtmp://", "http://", "https://"))
    if (not is_live) and (not Path(src).is_file()):
        raise HTTPException(status_code=404, detail=f"Video source not found: {src}")

    ok, details = probe_video_source(src)
    if not ok:
        err = details.get("error") or f"Unable to open or decode video source: {src}"
        logger.warning("[api/switch] Rejected source=%s reason=%s", src, err)
        raise HTTPException(status_code=422, detail=err)

    with STATE.lock:
        prev_frame_seq = STATE.frame_seq
        worker_active = STATE.worker_active
    seq = STATE.request_source(src)
    logger.info(
        "[api/switch] Queued switch seq=%d source=%s dims=%sx%s worker_active=%s prev_frame_seq=%d",
        seq,
        src,
        details.get("width", 0),
        details.get("height", 0),
        worker_active,
        prev_frame_seq,
    )
    return {
        "ok": True,
        "source": src,
        "seq": seq,
        "prev_frame_seq": prev_frame_seq,
        "worker_active": worker_active,
        "width": details.get("width", 0),
        "height": details.get("height", 0),
    }


@router.post("/videos/upload")
async def upload_video(
    request: Request,
    filename: str = Query("uploaded.mp4"),
    activate: bool = Query(True),
) -> dict:
    from app.pipeline import probe_video_source

    safe_base = Path(filename).name
    clean_name = re.sub(r"[^A-Za-z0-9._-]", "_", safe_base)
    if Path(clean_name).suffix.lower() not in (".mp4", ".avi", ".mov", ".mkv", ".webm"):
        raise HTTPException(status_code=400, detail="Unsupported video extension. Use mp4, avi, mov, mkv, or webm.")
    up_dir = Path(CONFIG.uploads_dir)
    up_dir.mkdir(parents=True, exist_ok=True)
    target = up_dir / clean_name
    total_bytes = 0
    with open(target, "wb") as f:
        async for chunk in request.stream():
            if chunk:
                f.write(chunk)
                total_bytes += len(chunk)
    if total_bytes == 0:
        target.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    rel = str(target).replace("\\", "/")
    seq = None
    prev_frame_seq = 0
    if activate:
        ok, details = probe_video_source(rel)
        if not ok:
            raise HTTPException(status_code=422, detail=details.get("error") or f"Uploaded video could not be decoded: {clean_name}")
        with STATE.lock:
            prev_frame_seq = STATE.frame_seq
        seq = STATE.request_source(rel)
    return {
        "ok": True,
        "filename": clean_name,
        "source": rel,
        "bytes": total_bytes,
        "activated": activate,
        "seq": seq,
        "prev_frame_seq": prev_frame_seq,
    }


@router.get("/zones")
def get_zones() -> dict:
    return {"zones": STATE.get_zones_list()}


@router.post("/zones", status_code=201)
def create_zone(payload: ZoneCreate) -> dict:
    try:
        zone = STATE.add_zone(payload.name, payload.polygon, payload.limit, area_sqm=payload.area_sqm)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"zone": zone}


@router.put("/zones/{name}")
def edit_zone(name: str, payload: ZoneUpdate) -> dict:
    try:
        zone = STATE.update_zone(
            name,
            polygon=payload.polygon,
            limit=payload.limit,
            area_sqm=payload.area_sqm,
            clear_area_sqm=payload.clear_area_sqm,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if zone is None:
        raise HTTPException(status_code=404, detail=f"Zone '{name}' not found.")
    return {"zone": zone}


@router.delete("/zones/{name}")
def remove_zone(name: str) -> dict:
    if not STATE.delete_zone(name):
        raise HTTPException(status_code=404, detail=f"Zone '{name}' not found.")
    return {"ok": True}


@router.post("/alerts/{alert_id}/{status}")
def set_status(alert_id: int, status: str) -> dict:
    if status in ("confirmed", "acknowledged", "resolved", "dismissed"):
        STATE.set_status(alert_id, status)
    return {"ok": True}


@router.post("/stream/pause")
def pause_stream() -> dict:
    return {"paused": STATE.set_paused(True)}


@router.post("/stream/resume")
def resume_stream() -> dict:
    return {"paused": STATE.set_paused(False)}


@router.post("/stream/toggle")
def toggle_stream_pause() -> dict:
    return {"paused": STATE.set_paused(not STATE.is_paused())}


@router.get("/alerts/{alert_id}/frame")
def get_alert_frame(alert_id: int) -> Response:
    jpg = STATE.get_alert_frame(alert_id)
    if jpg is None:
        raise HTTPException(status_code=404, detail="Alert frame not found.")
    return Response(content=jpg, media_type="image/jpeg")


def _replays_dir() -> Path:
    return Path(CONFIG.replays_dir)


def _validate_replay_name(name: str) -> str:
    if not _SAFE_NAME_RE.match(name) or ".." in name:
        raise HTTPException(status_code=400, detail="Invalid replay name.")
    return name


@router.get("/replays")
def list_replays() -> dict:
    rdir = _replays_dir()
    if not rdir.is_dir():
        return {"replays": []}
    items: list[dict] = []
    for mp4 in sorted(rdir.glob("*.mp4")):
        meta_path = mp4.with_suffix(".json")
        if not meta_path.is_file():
            continue
        name = mp4.stem
        info: dict = {
            "name": name,
            "video_url": f"/api/replays/{name}/video",
            "data_url": f"/api/replays/{name}/data",
        }
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            info["fps"] = meta.get("fps")
            frames = meta.get("frames") or []
            info["duration_s"] = frames[-1]["time_s"] if frames else 0.0
            info["frame_count"] = len(frames)
        except Exception:
            pass
        items.append(info)
    return {"replays": items}


@router.get("/replays/{name}/video")
def get_replay_video(name: str) -> FileResponse:
    safe = _validate_replay_name(name)
    path = _replays_dir() / f"{safe}.mp4"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Replay video not found.")
    return FileResponse(path, media_type="video/mp4")


@router.get("/replays/{name}/data")
def get_replay_data(name: str) -> FileResponse:
    safe = _validate_replay_name(name)
    path = _replays_dir() / f"{safe}.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Replay data not found.")
    return FileResponse(path, media_type="application/json")


def _render_custom_jpeg(
    data: FrameRenderData,
    show_heatmap: bool,
    show_boxes: bool,
    show_zones: bool,
    show_flow: bool,
    show_debug: bool,
    show_ids: bool = True,
    show_conf: bool = False,
) -> bytes | None:
    frame = data.heat_frame if show_heatmap else data.raw_frame
    if show_zones:
        frame = draw_zones(frame, data.zones_cfg, data.counts, risks=data.risks)
    if show_flow and data.flow_vectors:
        frame = draw_flow_arrows(frame, data.zones_cfg, data.flow_vectors)
    if show_debug and data.raw_boxes:
        frame = draw_raw_detections(frame, data.raw_boxes, data.raw_scores)
    if show_boxes:
        frame = draw_tracks(
            frame,
            data.tracks,
            max_box_age_ms=data.max_box_age_ms,
            debug=show_debug,
            show_ids=show_ids,
            show_conf=show_conf,
        )
    if not show_zones and not show_boxes and not (show_flow and data.flow_vectors) and not (show_debug and data.raw_boxes):
        frame = frame.copy()
    if data.stream_width > 0:
        frame = downscale_frame(frame, data.stream_width)
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), data.jpeg_quality])
    return buf.tobytes() if ok else None


async def _mjpeg_frames(
    heatmap: bool = True,
    boxes: bool = True,
    zones: bool = True,
    flow: bool = True,
    debug: bool = False,
    ids: bool = True,
    conf: bool = False,
) -> AsyncIterator[bytes]:
    last_seq = -1
    delay = 1.0 / max(CONFIG.stream_fps, 1.0)
    use_default = heatmap and boxes and zones and flow and ids and (not conf) and (not debug)
    emitted_first = False
    try:
        while True:
            default_jpg, render_data, seq = STATE.get_render_snapshot()
            if seq != last_seq:
                jpg = (
                    default_jpg
                    if (use_default or render_data is None)
                    else _render_custom_jpeg(
                        render_data,
                        heatmap,
                        boxes,
                        zones,
                        flow,
                        debug,
                        show_ids=ids,
                        show_conf=conf,
                    )
                )
                if jpg is not None:
                    last_seq = seq
                    if not emitted_first:
                        emitted_first = True
                        logger.info("[stream] Emitting first MJPEG frame seq=%d bytes=%d", seq, len(jpg))
                    header = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        b"Content-Length: " + str(len(jpg)).encode("ascii") + b"\r\n\r\n"
                    )
                    yield header + jpg + b"\r\n"
            await asyncio.sleep(delay)
    except asyncio.CancelledError:
        logger.debug("[stream] MJPEG client disconnected")
        return


@router.get("/stream")
async def stream(
    heatmap: bool = Query(True),
    boxes: bool = Query(True),
    zones: bool = Query(True),
    flow: bool = Query(True),
    debug: bool = Query(False),
    diag: bool = Query(False),
    ids: bool = Query(True),
    conf: bool = Query(False),
) -> StreamingResponse:
    return StreamingResponse(
        _mjpeg_frames(
            heatmap=heatmap,
            boxes=boxes,
            zones=zones,
            flow=flow,
            debug=(debug or diag),
            ids=ids,
            conf=conf,
        ),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
        },
    )
