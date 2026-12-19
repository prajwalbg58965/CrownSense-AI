import json
import logging
from pathlib import Path
import time
import cv2
import numpy as np
from app.config import CONFIG
from app.state import FrameRenderData, STATE
from app.core.behaviour import BehaviourAnalyzer
from app.core.calibration import CalibrationProfile, load_calibration
from app.core.counting import build_counting_backend
from app.core.detector import (
    Track,
    TrackFilter,
    downscale_frame,
    normalize_tiling_mode,
    scale_boxes,
    scale_tracks,
)
from app.core.draw import annotate_frame
from app.core.flow import OpticalFlowAnalyzer
from app.core.gpu import get_gpu_stats, model_device_str, resolve_device
from app.core.heatmap import Heatmap
from app.core.intelligence import CrowdIntelligenceEngine, compute_local_concentration
from app.core.models import Alert, Risk
from app.core.risk import SpeedTracker
from app.core.zones import (
    ZoneCrossingCounter,
    ZoneMap,
    effective_zone_capacity,
    load_zones,
    zone_density_display,
    zone_density_metrics,
)

logger = logging.getLogger("crowd_sense.pipeline")


class _DemoFeed:
    """Generates a synthetic crowd scene with persistent moving Track instances."""

    def __init__(self, width: int, height: int) -> None:
        self.w = width
        self.h = height
        self.rng = np.random.default_rng(0)
        self._next_id = 1
        self._agents: list[list[float]] = []  # [id, cx, cy, vx, vy]
        self._bg = self._make_background()
        self._last_ts: float | None = None

    def _make_background(self) -> np.ndarray:
        bg = np.full((self.h, self.w, 3), 24, dtype=np.uint8)
        for x in range(0, self.w, 40):
            cv2.line(bg, (x, 0), (x, self.h), (34, 39, 46), 1)
        for y in range(0, self.h, 40):
            cv2.line(bg, (0, y), (self.w, y), (34, 39, 46), 1)
        return bg

    def next_frame(self, now: float) -> tuple[np.ndarray, list[Track]]:
        dt = (1.0 / max(CONFIG.stream_fps, 1.0)) if self._last_ts is None else max(now - self._last_ts, 1e-3)
        self._last_ts = now
        target = int(18 + 14 * np.sin(now / 6.0))
        while len(self._agents) < target:
            cx = float(self.rng.uniform(30, self.w - 30))
            cy = float(self.rng.uniform(70, self.h - 20))
            vx = float(self.rng.uniform(-90, 90))
            vy = float(self.rng.uniform(-60, 60))
            self._agents.append([float(self._next_id), cx, cy, vx, vy])
            self._next_id += 1
        if len(self._agents) > target:
            self._agents = self._agents[:target]

        frame = self._bg.copy()
        tracks: list[Track] = []
        for agent in self._agents:
            tid, cx, cy, vx, vy = agent
            cx += vx * dt
            cy += vy * dt
            if cx < 20 or cx > self.w - 20:
                vx = -vx
                cx = float(np.clip(cx, 20, self.w - 20))
            if cy < 60 or cy > self.h - 15:
                vy = -vy
                cy = float(np.clip(cy, 60, self.h - 15))
            agent[1], agent[2], agent[3], agent[4] = cx, cy, vx, vy

            ix, iy = int(round(cx)), int(round(cy))
            cv2.rectangle(frame, (ix - 10, iy - 44), (ix + 10, iy), (90, 110, 130), -1)
            cv2.circle(frame, (ix, iy - 50), 7, (130, 150, 170), -1)
            tracks.append(Track(int(tid), cx, cy, (ix - 12, iy - 58, ix + 12, iy), conf=0.9))
        return frame, tracks


def _encode_jpeg(frame: np.ndarray, quality: int) -> bytes | None:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else None


def _encode_thumbnail(frame: np.ndarray, max_width: int, quality: int) -> bytes | None:
    thumb = downscale_frame(frame, max_width)
    return _encode_jpeg(thumb, quality)


def _build_zone_pipeline_parts(zone_specs):
    zmap = ZoneMap(zone_specs, default_limit=CONFIG.zone_limit)
    flow_analyzer = OpticalFlowAnalyzer(
        zmap.polygons,
        target_width=CONFIG.flow_width,
        interval_s=CONFIG.flow_interval_s,
        mag_thresh=CONFIG.flow_mag_thresh,
        direction_bins=CONFIG.flow_bins,
        common_dir_tol_rad=CONFIG.flow_dir_tol_rad,
    )
    return zmap, flow_analyzer


def counting_backend_kwargs(tracker=None) -> dict:
    """Return the exact keyword dict passed from pipeline.py to build_counting_backend."""
    return {
        "tracker": tracker,
        "weights_path": CONFIG.dmcount_weights,
        "density_every_n": CONFIG.density_every_n,
        "auto_threshold": CONFIG.auto_density_threshold,
        "dmcount_tile_size": CONFIG.dmcount_tile_size,
        "dmcount_tile_overlap": CONFIG.dmcount_tile_overlap,
        "model_path": CONFIG.model_path,
        "conf": CONFIG.conf,
        "person_class": CONFIG.person_class,
        "imgsz": CONFIG.imgsz,
        "tile_size": CONFIG.tile_size,
        "tile_overlap": CONFIG.tile_overlap,
        "tile_nms_iou": CONFIG.tile_nms_iou,
        "tile_iomin_thresh": CONFIG.tile_iomin_thresh,
        "tile_border_margin": CONFIG.tile_border_margin,
        "min_box_height": CONFIG.min_box_height,
        "auto_median_height": CONFIG.tile_auto_median_height,
        "create_conf": CONFIG.track_create_conf,
        "min_hits": CONFIG.track_min_hits,
        "max_box_age_ms": CONFIG.max_box_age_ms,
        "device": CONFIG.device,
    }


def _build_tracker(effective_tiling: str):
    from app.core.detector import PersonTracker

    return PersonTracker(
        CONFIG.model_path,
        CONFIG.conf,
        CONFIG.person_class,
        imgsz=CONFIG.imgsz,
        tiling=effective_tiling,
        tile_size=CONFIG.tile_size,
        tile_overlap=CONFIG.tile_overlap,
        tile_nms_iou=CONFIG.tile_nms_iou,
        tile_iomin_thresh=CONFIG.tile_iomin_thresh,
        tile_border_margin=CONFIG.tile_border_margin,
        min_box_height=CONFIG.min_box_height,
        auto_median_height=CONFIG.tile_auto_median_height,
        create_conf=CONFIG.track_create_conf,
        device=CONFIG.device,
        iou=CONFIG.nms_iou,
        use_half=CONFIG.use_half,
        sahi_interval=CONFIG.sahi_interval,
        min_box_width=CONFIG.min_box_width,
        max_box_aspect_ratio=CONFIG.max_box_aspect_ratio,
        track_buffer=CONFIG.track_buffer,
        track_match_thresh=CONFIG.track_match_thresh,
    )


def _resolve_source_fps(cap: cv2.VideoCapture | None, demo: bool) -> float:
    if demo or cap is None:
        return max(CONFIG.stream_fps, 1.0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if 1.0 <= fps <= 120.0:
        return fps
    return max(CONFIG.stream_fps, 1.0)


def is_live_camera(source: str | int) -> bool:
    """Return True if source is a camera index or live stream URL rather than a video file."""
    if isinstance(source, int):
        return True
    s = str(source).strip().lower()
    return s.isdigit() or s.startswith(("rtsp://", "rtmp://", "http://", "https://"))


def open_validated_capture(
    source: str | int,
    decode_first: bool = True,
) -> tuple[cv2.VideoCapture | None, np.ndarray | None, dict, str | None]:
    """Open VideoCapture, verify isOpened() and optional frame-0 decode, and return diagnostics."""
    live = is_live_camera(source)
    raw_str = str(source).strip()
    details: dict = {
        "source": raw_str,
        "filename": f"Camera {raw_str}" if live else Path(raw_str).name,
        "abs_path": raw_str if live else str(Path(raw_str).resolve()),
        "exists": True if live else Path(raw_str).is_file(),
        "is_live": live,
        "opened": False,
        "first_frame_ok": False,
        "width": 0,
        "height": 0,
        "fps": 0.0,
    }

    if not live and not details["exists"]:
        err = f"Video file not found: {details['filename']}"
        logger.warning("[source-check] source=%s abs=%s exists=False", raw_str, details["abs_path"])
        return None, None, details, err

    cap_arg: str | int = int(raw_str) if raw_str.isdigit() else raw_str
    cap = cv2.VideoCapture(cap_arg)
    opened = bool(cap.isOpened())
    details["opened"] = opened
    details["fps"] = round(float(cap.get(cv2.CAP_PROP_FPS) or 0.0), 2)

    if not opened:
        cap.release()
        err = f"Failed to open video capture for '{details['filename']}'."
        logger.warning(
            "[source-check] file=%s abs=%s exists=%s opened=False",
            details["filename"],
            details["abs_path"],
            details["exists"],
        )
        return None, None, details, err

    first_frame: np.ndarray | None = None
    if decode_first:
        ok, frame = cap.read()
        decoded = bool(ok and frame is not None and frame.size > 0)
        details["first_frame_ok"] = decoded
        if not decoded:
            cap.release()
            err = (
                f"Cannot decode frames from '{details['filename']}' "
                "(unsupported codec/compressed header or empty stream)."
            )
            logger.warning(
                "[source-check] file=%s abs=%s exists=%s opened=True first_frame_ok=False",
                details["filename"],
                details["abs_path"],
                details["exists"],
            )
            return None, None, details, err
        first_frame = frame
        details["height"], details["width"] = int(frame.shape[0]), int(frame.shape[1])

    logger.info(
        "[source-check] file=%s abs=%s exists=%s opened=%s first_frame_ok=%s dims=%dx%d fps=%.1f",
        details["filename"],
        details["abs_path"],
        details["exists"],
        details["opened"],
        details["first_frame_ok"],
        details["width"],
        details["height"],
        details["fps"],
    )
    return cap, first_frame, details, None


def probe_video_source(source: str | int) -> tuple[bool, dict]:
    """Probe whether a file/stream source opens and decodes frame 0 cleanly."""
    live = is_live_camera(source)
    if live:
        # Don't grab hardware webcam in API route while worker might be switching cleanly.
        return True, {
            "source": str(source).strip(),
            "filename": f"Camera {str(source).strip()}",
            "abs_path": str(source).strip(),
            "exists": True,
            "is_live": True,
            "opened": True,
            "first_frame_ok": True,
            "width": 0,
            "height": 0,
            "fps": 0.0,
            "error": None,
        }
    cap, _, details, err = open_validated_capture(source, decode_first=True)
    if cap is not None:
        cap.release()
    details["error"] = err
    return (err is None), details


def reset_playback_state(
    tracker,
    speed_tracker: SpeedTracker,
    behaviour_analyzer: BehaviourAnalyzer,
    flow_analyzer: OpticalFlowAnalyzer,
    crossing_counter: ZoneCrossingCounter,
    heatmap: Heatmap,
    track_filter: TrackFilter | None = None,
) -> None:
    """Reset per-stream state on video loop while keeping RiskScorer baselines intact."""
    if tracker is not None:
        tracker.reset()
    speed_tracker.reset()
    behaviour_analyzer.reset()
    flow_analyzer.reset()
    crossing_counter.reset()
    heatmap.reset()
    if track_filter is not None:
        track_filter.reset()


class _FrameProcessor:
    """Synchronous per-frame analytics, automatic crowd intelligence, heatmap, and annotation."""

    def __init__(self, zone_specs, calibration: CalibrationProfile | None = None, source_label: str = "") -> None:
        self.zmap, self.flow_analyzer = _build_zone_pipeline_parts(zone_specs)
        self.calibration = calibration if calibration is not None else CalibrationProfile()
        self.source_label = source_label
        self.intelligence = CrowdIntelligenceEngine(
            moderate_sqm=CONFIG.auto_moderate_sqm,
            high_sqm=CONFIG.auto_high_sqm,
            critical_sqm=CONFIG.auto_critical_sqm,
            rel_moderate=CONFIG.auto_rel_moderate,
            rel_high=CONFIG.auto_rel_high,
            rel_critical=CONFIG.auto_rel_critical,
            hysteresis=CONFIG.auto_hysteresis,
            min_persist_s=CONFIG.auto_min_persist_s,
            deescalate_s=CONFIG.auto_deescalate_s,
            cooldown_s=CONFIG.alert_cooldown_s,
            min_confidence=CONFIG.auto_min_confidence,
            ema_alpha=CONFIG.auto_ema_alpha,
        )
        self.speed_tracker = SpeedTracker()
        self.crossing_counter = ZoneCrossingCounter(self.zmap.zones.keys())
        self.behaviour_analyzer = BehaviourAnalyzer(
            min_age_frames=CONFIG.behaviour_min_age_frames,
            dwell_disp_px=CONFIG.behaviour_dwell_disp_px,
            turn_angle_rad=CONFIG.behaviour_turn_angle_rad,
            min_step_px=CONFIG.behaviour_min_step_px,
            turn_stride=CONFIG.behaviour_turn_stride,
        )
        self.heatmap = Heatmap(
            decay=CONFIG.heatmap_decay,
            blur_ksize=CONFIG.heatmap_blur_ksize,
            alpha=CONFIG.heatmap_alpha,
            point_radius=CONFIG.heatmap_radius,
            work_width=CONFIG.heatmap_work_width,
        )
        self.track_filter = TrackFilter(
            min_hits=CONFIG.track_min_hits,
            create_conf=CONFIG.track_create_conf,
            max_missed=CONFIG.track_max_missed,
            duplicate_iou_thresh=CONFIG.track_duplicate_iou,
            duplicate_iomin_thresh=CONFIG.track_duplicate_iomin,
        )
        self.latest_counts: dict[str, float] = {z: 0.0 for z in self.zmap.zones}
        self.latest_dmap: np.ndarray | None = None
        self.zone_tracks_map: dict[str, list[Track]] = {z: [] for z in self.zmap.zones}
        self.zone_local_conc: dict[str, float] = {z: 0.0 for z in self.zmap.zones}
        self.zone_speeds: dict[str, list[float]] = {z: [] for z in self.zmap.zones}
        self.zone_behaviour: dict = {}
        self.zone_crossings: dict[str, tuple[int, int]] = {z: (0, 0) for z in self.zmap.zones}

    def reload_zones(self, zone_specs) -> None:
        self.zmap, self.flow_analyzer = _build_zone_pipeline_parts(zone_specs)
        self.intelligence.reset_transient()

    def reload_calibration(self, calibration: CalibrationProfile) -> None:
        self.calibration = calibration
        self.intelligence.reset_transient()

    def reload_config(self) -> None:
        """Apply live intelligence thresholds and cooldown edits from Config."""
        self.intelligence.moderate_sqm = float(CONFIG.auto_moderate_sqm)
        self.intelligence.high_sqm = float(CONFIG.auto_high_sqm)
        self.intelligence.critical_sqm = float(CONFIG.auto_critical_sqm)
        self.intelligence.min_persist_s = max(0.0, float(CONFIG.auto_min_persist_s))
        self.intelligence.deescalate_s = max(0.0, float(CONFIG.auto_deescalate_s))
        self.intelligence.cooldown_s = max(0.0, float(CONFIG.alert_cooldown_s))

    def reset_for_loop(self, tracker) -> None:
        reset_playback_state(
            tracker,
            self.speed_tracker,
            self.behaviour_analyzer,
            self.flow_analyzer,
            self.crossing_counter,
            self.heatmap,
            track_filter=self.track_filter,
        )
        self.intelligence.reset_transient()
        self.latest_counts = {z: 0.0 for z in self.zmap.zones}
        self.latest_dmap = None
        self.zone_tracks_map = {z: [] for z in self.zmap.zones}
        self.zone_local_conc = {z: 0.0 for z in self.zmap.zones}
        self.zone_speeds = {z: [] for z in self.zmap.zones}
        self.zone_behaviour = {}
        self.zone_crossings = {z: (0, 0) for z in self.zmap.zones}

    def step(
        self,
        frame: np.ndarray,
        now: float,
        raw_tracks: list[Track] | None = None,
        dmap: np.ndarray | None = None,
        density_counts: dict[str, float] | None = None,
        ran_detection: bool = True,
    ) -> dict:
        h, w = frame.shape[:2]
        if ran_detection:
            active_tracks = self.track_filter.update(raw_tracks or [])
            counted = self.track_filter.counted_tracks()
            self.latest_dmap = dmap
            if dmap is not None and density_counts is not None:
                self.latest_counts = dict(density_counts)
            else:
                self.latest_counts = {
                    z: float(c)
                    for z, c in self.zmap.count_tracks(counted, w, h).items()
                }
            z_map: dict[str, list[Track]] = {z: [] for z in self.zmap.zones}
            for trk in counted:
                zn = self.zmap.locate(trk.cx, trk.cy, w, h)
                if zn is not None:
                    z_map[zn].append(trk)
            self.zone_tracks_map = z_map
            self.zone_local_conc = compute_local_concentration(counted, self.zmap, w, h)
            self.zone_speeds = self.speed_tracker.update(counted, self.zmap, w, h, now)
            self.zone_behaviour = self.behaviour_analyzer.update(counted, self.zmap, w, h)
            self.zone_crossings = self.crossing_counter.update(counted, self.zmap, w, h)
        else:
            active_tracks = self.track_filter.active_tracks()

        counts = {z: self.latest_counts.get(z, 0.0) for z in self.zmap.zones}
        pts = [(t.cx, t.cy) for t in active_tracks]

        t_flow0 = time.perf_counter()
        zone_flow = self.flow_analyzer.update(frame, now=now)
        flow_ms = (time.perf_counter() - t_flow0) * 1000.0

        zone_masks = self.zmap.masks(h, w)
        zone_areas = self.zmap.areas(h, w)
        flow_vectors = {z: (fs.mean_dx, fs.mean_dy) for z, fs in zone_flow.items()}

        t_heat0 = time.perf_counter()
        heat_frame = (
            self.heatmap.overlay(frame, density_map=self.latest_dmap)
            if self.latest_dmap is not None
            else self.heatmap.overlay(frame, points=pts if ran_detection else None)
        )
        heat_intensities, hottest_zone = self.heatmap.zone_intensities(zone_masks)
        heatmap_ms = (time.perf_counter() - t_heat0) * 1000.0

        zones: dict[str, dict] = {}
        risks: dict[str, str] = {}
        new_alerts: list[Alert] = []
        for z, c in counts.items():
            z_limit = self.zmap.limit_for(z, None)
            area_px = zone_areas.get(z, 0)
            cal_sqm = (
                self.calibration.polygon_area_sqm(self.zmap.polygons[z], w, h)
                if self.calibration.is_calibrated
                else None
            )
            area_sqm = cal_sqm if (cal_sqm is not None and cal_sqm > 0) else self.zmap.areas_sqm.get(z)
            eff_cap, cap_src = effective_zone_capacity(
                z_limit,
                area_px,
                area_sqm=area_sqm,
                people_per_100k_px=CONFIG.estimated_people_per_100k_px,
                people_per_sqm=CONFIG.estimated_people_per_sqm,
            )
            per_1k, density_norm = zone_density_metrics(c, area_px, CONFIG.density_high_per_1k, area_sqm=area_sqm)
            d_disp = zone_density_display(c, area_px, area_sqm=area_sqm)
            fs = zone_flow.get(z)
            in_c, out_c = self.zone_crossings.get(z, (0, 0))
            assess = self.intelligence.assess_zone(
                zone=z,
                source=self.source_label or "default",
                count=c,
                area_px=area_px,
                area_sqm=area_sqm,
                zone_tracks=self.zone_tracks_map.get(z, []),
                local_conc=self.zone_local_conc.get(z, 0.0),
                flow=fs,
                behaviour=self.zone_behaviour.get(z),
                speeds=self.zone_speeds.get(z, []),
                now=now,
                explicit_limit=z_limit,
            )
            display_count = round(float(c), 1) if self.latest_dmap is not None else int(round(c))
            cap_display = int(round(eff_cap))
            occ_pct = round(min(150.0, assess.severity_score * 100.0), 1)
            b_rec = self.intelligence.baseline.records.get(z)
            zones[z] = {
                "count": display_count,
                "limit": z_limit,
                "capacity": cap_display if z_limit is not None else None,
                "capacity_source": cap_src,
                "area_sqm": round(area_sqm, 2) if area_sqm is not None else None,
                "calibrated": bool(area_sqm is not None and area_sqm > 0),
                "occupancy_pct": occ_pct,
                "area_px": area_px,
                "density_per_1k": round(per_1k, 4),
                "density_norm": round(density_norm, 3),
                "density_sqm": assess.density_sqm,
                "relative_concentration": assess.relative_concentration,
                "local_concentration": assess.local_concentration,
                "density_value": d_disp["density_value"],
                "density_unit": d_disp["density_unit"],
                "density_is_physical": d_disp["density_is_physical"],
                "heat_intensity": heat_intensities.get(z, 0.0),
                "flow_speed": assess.avg_speed,
                "speed_unit": assess.speed_unit,
                "density_slope": assess.density_slope,
                "congestion_duration_s": assess.congestion_duration_s,
                "mean_confidence": assess.mean_confidence,
                "baseline_pop": round(b_rec.pop_ema, 1) if b_rec else None,
                "baseline_speed": round(b_rec.speed_ema, 1) if b_rec else None,
                "in_count": in_c,
                "out_count": out_c,
                "score": assess.severity_score,
                "risk": assess.risk.value,
                "cause": assess.reason,
                "reason": assess.reason,
                "supporting_metrics": assess.supporting_metrics,
                "updated_ts": now,
            }
            risks[z] = assess.risk.value
            new_alerts.extend(assess.auto_alerts)

        t_draw0 = time.perf_counter()
        display = annotate_frame(
            heat_frame,
            self.zmap.polygons,
            counts,
            active_tracks,
            risks=risks,
            flow_vectors=flow_vectors,
            max_box_age_ms=CONFIG.max_box_age_ms,
            debug=False,
        )
        draw_ms = (time.perf_counter() - t_draw0) * 1000.0

        return {
            "display": display,
            "heat_frame": heat_frame,
            "tracks": active_tracks,
            "counts": counts,
            "risks": risks,
            "flow_vectors": flow_vectors,
            "zones": zones,
            "hottest_zone": hottest_zone,
            "alerts": new_alerts,
            "flow_ms": flow_ms,
            "heatmap_ms": heatmap_ms,
            "draw_ms": draw_ms,
        }


def run(
    source: str | int,
    demo: bool = False,
    show: bool = False,
    tiling: bool | str = CONFIG.tiling,
    counting_backend: str = CONFIG.counting_backend,
    loop_video: bool = CONFIG.loop_video,
) -> None:
    """Single-loop synchronized pipeline: read -> detect/track every N -> draw -> publish."""
    zone_specs, seen_zones_ver = STATE.get_zones_snapshot()
    cal_prof, seen_cal_ver = STATE.get_calibration_snapshot()
    camera_label = "Synthetic Demo Feed" if demo else (f"Camera {source}" if is_live_camera(source) else Path(str(source)).name)
    proc_pipe = _FrameProcessor(zone_specs, calibration=cal_prof, source_label=camera_label)
    try:
        proc_pipe.intelligence.baseline.load(STATE.db.load_baselines(camera_label))
    except Exception:
        pass

    tiling_mode = normalize_tiling_mode(tiling)
    mode = "tiled" if (tiling_mode != "off" and counting_backend == "yolo") else counting_backend
    effective_tiling = tiling_mode if tiling_mode != "off" else ("on" if mode == "tiled" else "off")
    active_backend = "demo" if demo else mode

    tracker = None
    counter = None
    cap = None
    pending_first_frame: np.ndarray | None = None
    current_source = source
    live_camera = (not demo) and is_live_camera(current_source)
    demo_feed = _DemoFeed(CONFIG.demo_width, CONFIG.demo_height) if demo else None
    active_device = "cpu" if demo else resolve_device(CONFIG.device)
    init_err: str | None = None
    if not demo:
        tracker = _build_tracker(effective_tiling)
        counter = build_counting_backend(mode, **counting_backend_kwargs(tracker))
        cap, pending_first_frame, _, init_err = open_validated_capture(current_source, decode_first=not live_camera)
        actual_dev = model_device_str(getattr(tracker, "model", None))
        logger.info("Pipeline started: backend=%s configured_device=%s model_device=%s", active_backend, active_device, actual_dev)
    else:
        logger.info("Pipeline started in demo mode on device=%s", active_device)

    gpu_stats = get_gpu_stats(active_device)
    last_gpu_poll = time.perf_counter()
    last_db_save = time.perf_counter()
    last_baseline_save = time.perf_counter()

    source_fps = _resolve_source_fps(cap, demo)
    frame_interval = 1.0 / max(source_fps, 1.0)
    seen_cfg_ver = STATE.get_config_version()
    _, seen_src_seq = STATE.pop_source_request(-1)

    with STATE.lock:
        STATE.worker_active = True
        STATE.backend = active_backend
        STATE.zone_limit = CONFIG.zone_limit
        STATE.camera_source = camera_label
        STATE.stream_status = "error" if init_err else ("paused" if STATE.paused else "live")
        STATE.source_error = init_err
        STATE.stream_mode = "sync"
        STATE.gpu = gpu_stats

    if init_err:
        logger.error("Initial video source failed: %s", init_err)
        STATE.push_system_alert(camera_label, init_err, Risk.HIGH)
    elif (not demo) and (not gpu_stats.get("using_gpu", False)):
        STATE.push_system_alert(camera_label, "GPU CUDA unavailable; running inference on CPU.", Risk.MODERATE)

    frame_idx = 0
    backoff_s = 0.25
    failures = 0
    video_fps_ema = 0.0
    det_fps_ema = 0.0
    last_det_ms = 0.0
    prev_loop_tick = time.perf_counter()
    prev_det_tick: float | None = None
    last_log_ts = 0.0
    latest_diag: dict = {
        "raw_count": 0,
        "filtered_count": 0,
        "active_track_ids": [],
        "lost_track_count": 0,
        "inference_res": f"{CONFIG.imgsz}x{CONFIG.imgsz}",
        "sahi_active": False,
        "tile_count": 0,
        "tiling_mode": effective_tiling,
        "detect_ms": 0.0,
        "mean_raw_conf": 0.0,
        "min_raw_conf": 0.0,
        "max_raw_conf": 0.0,
    }
    latest_raw_boxes: list[list[float]] = []
    latest_raw_scores: list[float] = []

    try:
        while True:
            # Handle dynamic camera/uploaded video source switching
            new_src, next_seq = STATE.pop_source_request(seen_src_seq)
            if new_src is not None:
                seen_src_seq = next_seq
                logger.info("[switch] Handling source request seq=%d new_source=%s", seen_src_seq, new_src)
                if cap is not None:
                    cap.release()
                    cap = None
                    logger.info("[switch] Released previous VideoCapture")
                if tracker is None:
                    tracker = _build_tracker(effective_tiling)
                    counter = build_counting_backend(mode, **counting_backend_kwargs(tracker))
                    active_backend = mode

                current_source = new_src
                live_camera = is_live_camera(current_source)
                camera_label = f"Camera {current_source}" if live_camera else Path(str(current_source)).name
                proc_pipe.source_label = camera_label
                demo_feed = None
                pending_first_frame = None

                with STATE.lock:
                    STATE.camera_source = camera_label
                    STATE.stream_status = "loading"
                    STATE.source_error = None

                cap, pending_first_frame, det_info, open_err = open_validated_capture(
                    current_source, decode_first=not live_camera
                )
                if open_err is not None or cap is None:
                    err_txt = open_err or f"Unable to open {camera_label}"
                    logger.error("[switch] Source validation failed for %s: %s", current_source, err_txt)
                    STATE.set_source_error(err_txt, active_seq=seen_src_seq)
                    STATE.push_system_alert(camera_label, err_txt, Risk.HIGH)
                    time.sleep(0.05)
                    continue

                proc_pipe.reset_for_loop(tracker)
                frame_idx = 0
                failures = 0
                backoff_s = 0.25
                video_fps_ema = 0.0
                det_fps_ema = 0.0
                last_det_ms = 0.0
                prev_det_tick = None
                prev_loop_tick = time.perf_counter()
                STATE.set_paused(False)
                try:
                    proc_pipe.intelligence.baseline.load(STATE.db.load_baselines(camera_label))
                except Exception:
                    pass
                source_fps = _resolve_source_fps(cap, False)
                frame_interval = 1.0 / max(source_fps, 1.0)
                with STATE.lock:
                    STATE.camera_source = camera_label
                    STATE.backend = active_backend
                    STATE.stream_status = "loading"
                    STATE.source_error = None
                logger.info(
                    "[switch] Worker opened source=%s dims=%dx%d fps=%.1f (processing first frame)",
                    current_source,
                    det_info.get("width", 0),
                    det_info.get("height", 0),
                    source_fps,
                )

            if STATE.is_paused() and pending_first_frame is None:
                now_mono = time.perf_counter()
                if (now_mono - last_gpu_poll) >= 1.0:
                    gpu_stats = get_gpu_stats(active_device)
                    last_gpu_poll = now_mono
                    with STATE.lock:
                        STATE.gpu = gpu_stats
                time.sleep(0.05)
                prev_loop_tick = time.perf_counter()
                prev_det_tick = None
                continue

            if demo_feed is None and cap is None:
                time.sleep(0.1)
                prev_loop_tick = time.perf_counter()
                continue

            loop_start = time.perf_counter()
            latest_specs, z_ver = STATE.get_zones_snapshot()
            if z_ver != seen_zones_ver:
                seen_zones_ver = z_ver
                proc_pipe.reload_zones(latest_specs)
            latest_cal, c_ver = STATE.get_calibration_snapshot()
            if c_ver != seen_cal_ver:
                seen_cal_ver = c_ver
                proc_pipe.reload_calibration(latest_cal)
            cfg_ver = STATE.get_config_version()
            if cfg_ver != seen_cfg_ver:
                seen_cfg_ver = cfg_ver
                proc_pipe.reload_config()
                if tracker is not None:
                    tracker.conf = CONFIG.conf
            detect_every_n = max(1, int(CONFIG.detect_every_n))

            now = time.time()
            is_first_switch_frame = False
            if demo_feed is not None:
                raw, d_tracks = demo_feed.next_frame(now)
                frame = downscale_frame(raw, CONFIG.processing_width)
                det_src = None
            else:
                assert cap is not None
                if pending_first_frame is not None:
                    ok, raw = True, pending_first_frame
                    pending_first_frame = None
                    is_first_switch_frame = True
                else:
                    ok, raw = cap.read()
                if not ok or raw is None or raw.size == 0:
                    if live_camera:
                        failures += 1
                        STATE.set_stream_status("disconnected")
                        if failures == 2:
                            STATE.push_system_alert(camera_label, f"Camera read interrupted ({camera_label}); retrying.", Risk.HIGH)
                        backoff_s = min(5.0, backoff_s * 2.0)
                        logger.warning("Camera read failed; retrying in %.2fs", backoff_s)
                        time.sleep(backoff_s)
                        if failures >= 2:
                            cap.release()
                            cap_arg = int(current_source) if str(current_source).isdigit() else str(current_source)
                            cap = cv2.VideoCapture(cap_arg)
                        prev_loop_tick = time.perf_counter()
                        continue

                    if loop_video:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, raw = cap.read()
                        if not ok:
                            cap.release()
                            cap = cv2.VideoCapture(str(current_source))
                            ok, raw = cap.read()
                        if ok and raw is not None and raw.size > 0:
                            proc_pipe.reset_for_loop(tracker)
                            frame_idx = 0
                            prev_det_tick = None
                            prev_loop_tick = time.perf_counter()
                            logger.info("Video source reached end; looped to frame 0")
                        else:
                            err_txt = f"Video stream stopped decoding ({camera_label})."
                            logger.error(err_txt)
                            cap.release()
                            cap = None
                            STATE.set_source_error(err_txt, active_seq=seen_src_seq)
                            STATE.push_system_alert(camera_label, err_txt, Risk.HIGH)
                            time.sleep(0.1)
                            continue
                    else:
                        logger.info("Video source ended (loop_video=False); waiting for next source")
                        cap.release()
                        cap = None
                        STATE.set_stream_status("ended")
                        STATE.push_system_alert(camera_label, f"Video playback ended ({camera_label}).", Risk.MODERATE)
                        time.sleep(0.1)
                        continue
                else:
                    if failures > 0:
                        failures = 0
                        backoff_s = 0.25
                        STATE.set_stream_status("live")

                try:
                    frame = downscale_frame(raw, CONFIG.processing_width)
                except Exception as exc:
                    logger.exception("Frame preprocessing failed on %s: %s", camera_label, exc)
                    time.sleep(0.05)
                    continue
                det_src = raw if (effective_tiling != "off" or CONFIG.imgsz > CONFIG.processing_width) else frame
                d_tracks = None

            ran_detection = (frame_idx % detect_every_n) == 0
            frame_idx += 1
            proc_h, proc_w = frame.shape[:2]

            raw_tracks: list[Track] | None = None
            dmap: np.ndarray | None = None
            density_counts: dict[str, float] | None = None

            if ran_detection:
                t_det0 = time.perf_counter()
                if d_tracks is not None:
                    raw_tracks = scale_tracks(
                        d_tracks, (CONFIG.demo_width, CONFIG.demo_height), (proc_w, proc_h)
                    )
                    diag_boxes = scale_boxes(
                        [t.box for t in d_tracks], (CONFIG.demo_width, CONFIG.demo_height), (proc_w, proc_h)
                    )
                    latest_raw_boxes = [[round(float(v), 1) for v in b] for b in diag_boxes]
                    latest_raw_scores = [round(float(t.conf), 3) for t in d_tracks]
                    latest_diag = {
                        "raw_count": len(d_tracks),
                        "filtered_count": len(raw_tracks),
                        "active_track_ids": [int(t.id) for t in raw_tracks],
                        "lost_track_count": 0,
                        "inference_res": f"{CONFIG.demo_width}x{CONFIG.demo_height}",
                        "sahi_active": False,
                        "tile_count": 0,
                        "tiling_mode": "demo",
                        "detect_ms": 0.0,
                        "mean_raw_conf": round(float(np.mean(latest_raw_scores)) if latest_raw_scores else 0.0, 3),
                        "min_raw_conf": round(float(np.min(latest_raw_scores)) if latest_raw_scores else 0.0, 3),
                        "max_raw_conf": round(float(np.max(latest_raw_scores)) if latest_raw_scores else 0.0, 3),
                    }
                else:
                    assert tracker is not None and counter is not None and det_src is not None
                    det_tracks = tracker(det_src)
                    det_h, det_w = det_src.shape[:2]
                    raw_tracks = scale_tracks(det_tracks, (det_w, det_h), (proc_w, proc_h))
                    t_diag = getattr(tracker, "last_diagnostics", {}) or {}
                    diag_raw = t_diag.get("raw_boxes", [])
                    if diag_raw:
                        scaled_raw = scale_boxes(diag_raw, (det_w, det_h), (proc_w, proc_h))
                        latest_raw_boxes = [[round(float(v), 1) for v in b] for b in scaled_raw]
                    else:
                        latest_raw_boxes = []
                    latest_raw_scores = list(t_diag.get("raw_scores", []))
                    latest_diag = {
                        "raw_count": int(t_diag.get("raw_count", len(det_tracks))),
                        "filtered_count": int(t_diag.get("filtered_count", len(det_tracks))),
                        "active_track_ids": list(t_diag.get("active_track_ids", [t.id for t in raw_tracks])),
                        "lost_track_count": int(t_diag.get("lost_track_count", 0)),
                        "inference_res": str(t_diag.get("inference_res", f"{CONFIG.imgsz}x{CONFIG.imgsz}")),
                        "sahi_active": bool(t_diag.get("sahi_active", False)),
                        "tile_count": int(t_diag.get("tile_count", 0)),
                        "tiling_mode": str(t_diag.get("tiling_mode", effective_tiling)),
                        "detect_ms": float(t_diag.get("detect_ms", 0.0)),
                        "mean_raw_conf": round(float(np.mean(latest_raw_scores)) if latest_raw_scores else 0.0, 3),
                        "min_raw_conf": round(float(np.min(latest_raw_scores)) if latest_raw_scores else 0.0, 3),
                        "max_raw_conf": round(float(np.max(latest_raw_scores)) if latest_raw_scores else 0.0, 3),
                    }
                    if mode in ("dmcount", "auto"):
                        density_counts = counter.count_zones(frame, proc_pipe.zmap, tracks=raw_tracks)
                        dmap = counter.last_density
                last_det_ms = (time.perf_counter() - t_det0) * 1000.0
                now_det = time.perf_counter()
                if prev_det_tick is not None:
                    dt_det = max(now_det - prev_det_tick, 1e-4)
                    inst_dfps = 1.0 / dt_det
                    det_fps_ema = inst_dfps if det_fps_ema == 0.0 else (0.8 * det_fps_ema + 0.2 * inst_dfps)
                prev_det_tick = now_det

            out = proc_pipe.step(
                frame,
                now=now,
                raw_tracks=raw_tracks,
                dmap=dmap,
                density_counts=density_counts,
                ran_detection=ran_detection,
            )

            t_enc0 = time.perf_counter()
            stream_frame = downscale_frame(out["display"], CONFIG.stream_width)
            jpg = _encode_jpeg(stream_frame, CONFIG.stream_jpeg_quality)
            encode_ms = (time.perf_counter() - t_enc0) * 1000.0

            if out["alerts"]:
                thumb_jpg = _encode_thumbnail(
                    out["display"], CONFIG.alert_thumb_width, CONFIG.stream_jpeg_quality
                )
                for alert in out["alerts"]:
                    alert.frame_jpg = thumb_jpg
                    STATE.push_alert(alert)

            loop_now = time.perf_counter()
            if (loop_now - last_gpu_poll) >= 1.0:
                gpu_stats = get_gpu_stats(active_device)
                last_gpu_poll = loop_now
            if (loop_now - last_db_save) >= CONFIG.telemetry_save_interval_s:
                last_db_save = loop_now
                rows = [
                    (
                        now,
                        camera_label,
                        zn,
                        float(zv["count"]),
                        zv["density_sqm"],
                        float(zv["relative_concentration"]),
                        float(zv["flow_speed"]),
                        str(zv["risk"]),
                    )
                    for zn, zv in out["zones"].items()
                ]
                try:
                    STATE.db.insert_telemetry_batch(rows)
                except Exception:
                    pass
            if (loop_now - last_baseline_save) >= 10.0:
                last_baseline_save = loop_now
                try:
                    for rec in proc_pipe.intelligence.baseline.records.values():
                        STATE.db.save_baseline(rec)
                except Exception:
                    pass
            dt_loop = max(loop_now - prev_loop_tick, 1e-4)
            prev_loop_tick = loop_now
            inst_vfps = 1.0 / dt_loop
            video_fps_ema = inst_vfps if video_fps_ema == 0.0 else (0.8 * video_fps_ema + 0.2 * inst_vfps)

            stage_ms = {
                "detect": round(last_det_ms, 1),
                "flow": round(out["flow_ms"], 1),
                "heatmap": round(out["heatmap_ms"], 1),
                "draw": round(out["draw_ms"], 1),
                "encode": round(encode_ms, 1),
            }

            if (now - last_log_ts) >= 1.0:
                last_log_ts = now
                logger.info(
                    "stages ms | detect=%.1f flow=%.1f heatmap=%.1f draw=%.1f encode=%.1f | vfps=%.1f dfps=%.1f dev=%s",
                    stage_ms["detect"],
                    stage_ms["flow"],
                    stage_ms["heatmap"],
                    stage_ms["draw"],
                    stage_ms["encode"],
                    video_fps_ema,
                    det_fps_ema,
                    gpu_stats.get("device", active_device),
                )

            render_data = FrameRenderData(
                raw_frame=frame,
                heat_frame=out["heat_frame"],
                zones_cfg=proc_pipe.zmap.polygons,
                counts=out["counts"],
                tracks=list(out["tracks"]),
                risks=out["risks"],
                jpeg_quality=CONFIG.stream_jpeg_quality,
                flow_vectors=out["flow_vectors"],
                stream_width=CONFIG.stream_width,
                max_box_age_ms=CONFIG.max_box_age_ms,
                raw_boxes=list(latest_raw_boxes),
                raw_scores=list(latest_raw_scores),
            )
            diag_payload = {
                **latest_diag,
                "active_track_ids": [int(t.id) for t in out["tracks"]],
                "confirmed_count": len(out["tracks"]),
            }

            with STATE.lock:
                STATE.zones = out["zones"]
                STATE.hottest_zone = out["hottest_zone"]
                STATE.fps = video_fps_ema
                STATE.video_fps = video_fps_ema
                STATE.detection_fps = det_fps_ema
                STATE.inference_ms = last_det_ms
                STATE.stage_ms = stage_ms
                STATE.backend = active_backend
                STATE.stream_mode = "sync"
                STATE.gpu = gpu_stats
                STATE.diagnostics = diag_payload
                STATE.zone_limit = CONFIG.zone_limit
                STATE.stream_status = "paused" if STATE.paused else "live"
                STATE.source_error = None
                STATE.active_source_seq = max(STATE.active_source_seq, seen_src_seq)
                if jpg is not None:
                    STATE.frame_jpg = jpg
                    STATE.render_data = render_data
                    STATE.frame_seq += 1
                    published_seq = STATE.frame_seq
                else:
                    published_seq = STATE.frame_seq

            if is_first_switch_frame:
                logger.info(
                    "[switch] First processed frame ready: source=%s active_seq=%d frame_seq=%d proc=%dx%d jpg_bytes=%d",
                    camera_label,
                    seen_src_seq,
                    published_seq,
                    proc_w,
                    proc_h,
                    len(jpg) if jpg else 0,
                )

            if show:
                cv2.imshow("Crowd Sense", out["display"])
                if cv2.waitKey(1) == 27:
                    break

            elapsed = time.perf_counter() - loop_start
            if elapsed < frame_interval:
                time.sleep(frame_interval - elapsed)
            else:
                time.sleep(0.001)
    finally:
        with STATE.lock:
            STATE.worker_active = False
        if cap is not None:
            cap.release()
        if show:
            cv2.destroyAllWindows()


def _resolve_replay_paths(source: str | Path, out: str | Path | None) -> tuple[Path, Path]:
    if out is None or not str(out).strip():
        base = Path(CONFIG.replays_dir) / Path(source).stem
    else:
        p = Path(out)
        if p.suffix.lower() in (".mp4", ".json"):
            p = p.with_suffix("")
        if len(p.parts) == 1:
            p = Path(CONFIG.replays_dir) / p
        base = p
    base.parent.mkdir(parents=True, exist_ok=True)
    return base.with_suffix(".mp4"), base.with_suffix(".json")


def _open_h264_writer(path: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    for codec in ("avc1", "H264", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, (width, height))
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"Failed to open VideoWriter for {path}")


def run_offline(
    source: str | Path,
    out: str | Path | None = None,
    tiling: bool | str = CONFIG.tiling,
    counting_backend: str = CONFIG.counting_backend,
    tracker=None,
    counter=None,
) -> tuple[Path, Path]:
    """Process every frame at full quality with no time limit, writing H.264 MP4 and replay JSON."""
    mp4_path, json_path = _resolve_replay_paths(source, out)
    zone_specs = load_zones(CONFIG.zones_path, CONFIG.zones, CONFIG.zone_limit)
    proc_pipe = _FrameProcessor(zone_specs)

    tiling_mode = normalize_tiling_mode(tiling)
    mode = "tiled" if (tiling_mode != "off" and counting_backend == "yolo") else counting_backend
    effective_tiling = tiling_mode if tiling_mode != "off" else ("on" if mode == "tiled" else "off")

    if tracker is None:
        tracker = _build_tracker(effective_tiling)
    if counter is None:
        kwargs = counting_backend_kwargs(tracker)
        kwargs["density_every_n"] = 1
        counter = build_counting_backend(mode, **kwargs)

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {source}")

    fps = _resolve_source_fps(cap, demo=False)
    writer = None
    frames_data: list[dict] = []
    alerts_data: list[dict] = []
    next_alert_id = 1
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            if writer is None:
                writer = _open_h264_writer(mp4_path, fps, w, h)

            video_ts = frame_idx / fps
            raw_tracks = tracker(frame)
            dmap = None
            density_counts = None
            if mode in ("dmcount", "auto"):
                density_counts = counter.count_zones(frame, proc_pipe.zmap, tracks=raw_tracks)
                dmap = counter.last_density

            res = proc_pipe.step(
                frame,
                now=video_ts,
                raw_tracks=raw_tracks,
                dmap=dmap,
                density_counts=density_counts,
                ran_detection=True,
            )
            writer.write(res["display"])

            frames_data.append({
                "frame_index": frame_idx,
                "time_s": round(video_ts, 3),
                "zones": res["zones"],
                "hottest_zone": res["hottest_zone"],
            })
            for alert in res["alerts"]:
                alerts_data.append({
                    "id": next_alert_id,
                    "kind": alert.kind,
                    "zone": alert.zone,
                    "message": alert.message,
                    "risk": alert.risk.value,
                    "status": alert.status,
                    "time_s": round(video_ts, 3),
                    "count": alert.count,
                    "limit": alert.limit,
                    "occupancy_pct": alert.occupancy_pct,
                    "density_per_1k": alert.density_per_1k,
                    "reason": alert.reason,
                })
                next_alert_id += 1

            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    payload = {
        "name": mp4_path.stem,
        "source": str(source),
        "fps": round(fps, 3),
        "zone_limit": CONFIG.zone_limit,
        "backend": mode,
        "frames": frames_data,
        "alerts": alerts_data,
    }
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Offline replay written: %s (%d frames) & %s", mp4_path, frame_idx, json_path)
    return mp4_path, json_path
