from dataclasses import dataclass, field


@dataclass
class Config:
    model_path: str = "yolov8m.pt"        # yolov8m balanced for dense surveillance recall & precision
    device: str = "auto"                  # "auto" (prefers CUDA GPU) | "cuda:0" | "cpu"
    person_class: int = 0
    imgsz: int = 1280
    conf: float = 0.14
    nms_iou: float = 0.60                 # preserve close/adjacent people in crowded groups
    use_half: bool = True                 # FP16 half-precision automatically enabled on CUDA
    tiling: str = "auto"                  # "off" | "on" | "auto"
    tile_size: int = 640
    tile_overlap: float = 0.25
    tile_nms_iou: float = 0.55
    tile_iomin_thresh: float = 0.72
    tile_border_margin: float = 2.0
    sahi_interval: int = 3                # run batched SAHI every N detection cycles in "auto" mode
    min_box_height: int = 14
    min_box_width: int = 8
    max_box_aspect_ratio: float = 1.8     # filter flat non-human artifacts (shoes, bags, banners)
    tile_auto_median_height: float = 120.0
    # Counting backend: "yolo" | "tiled" | "dmcount" | "auto"
    counting_backend: str = "yolo"
    dmcount_weights: str = "models/dmcount_qnrf.pth"
    density_every_n: int = 10
    auto_density_threshold: float = 20.0
    dmcount_tile_size: int = 640
    dmcount_tile_overlap: float = 0.2
    # zones: name -> polygon in relative coords (0..1); overridden by data/zones.json at startup
    zones_path: str = "data/zones.json"
    zones: dict[str, list[tuple[float, float]]] = field(default_factory=lambda: {
        "A": [(0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0)],
        "B": [(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)],
    })
    zone_limit: int = 40                  # default explicit zone capacity (people)
    estimated_people_per_100k_px: float = 15.0  # documented image-space fallback capacity estimate
    estimated_people_per_sqm: float = 2.0       # capacity estimate when physical area_sqm is known
    density_high_per_1k: float = 0.20     # people per 1,000 px for 1.0 normalized visual density bar
    overcrowding_hold_s: float = 3.0      # consecutive seconds above limit before alert
    alert_cooldown_s: float = 30.0
    alert_thumb_width: int = 320
    heatmap_decay: float = 0.92
    heatmap_blur_ksize: int = 41
    heatmap_alpha: float = 0.45
    heatmap_radius: int = 10
    heatmap_work_width: int = 320         # downscaled working width for fast blur/colormap
    stream_jpeg_quality: int = 75
    stream_fps: float = 25.0
    processing_width: int = 1280
    stream_width: int = 960
    detect_every_n: int = 2
    stream_mode: str = "sync"             # single synchronized mode
    replays_dir: str = "data/replays"
    uploads_dir: str = "data/uploads"
    videos_dir: str = "data/videos"
    calibration_path: str = "data/calibration.json"
    db_path: str = "data/crowdsense.db"
    telemetry_save_interval_s: float = 1.0
    max_box_age_ms: float = 700.0
    track_min_hits: int = 2               # consecutive matched detections before confirming track
    track_create_conf: float = 0.16       # allow distant valid people while min_hits suppresses 1-frame FP
    track_max_missed: int = 1             # keep tracks matched in current or previous detection only
    track_buffer: int = 45                # ByteTrack internal occlusion recovery window (frames)
    track_match_thresh: float = 0.85      # ByteTrack IoU cost threshold for stable ID association
    track_duplicate_iou: float = 0.65     # suppress duplicate overlapping track IDs
    track_duplicate_iomin: float = 0.70   # suppress partial boxes contained in another track box
    loop_video: bool = True
    demo_width: int = 640
    demo_height: int = 480
    port: int = 8000
    # Phase 3: optical flow & track behaviour
    flow_width: int = 320
    flow_every_n: int = 3
    flow_interval_s: float = 0.25
    flow_mag_thresh: float = 8.0
    flow_high_mag: float = 60.0
    flow_chaos_mag: float = 35.0
    flow_bins: int = 8
    flow_dir_tol_rad: float = 0.785398
    behaviour_min_age_frames: int = 30
    behaviour_dwell_disp_px: float = 25.0
    behaviour_turn_angle_rad: float = 1.570796
    behaviour_min_step_px: float = 8.0
    behaviour_turn_stride: int = 5
    speed_run_thresh: float = 150.0
    # Automatic crowd intelligence defaults (Fruin LOS density thresholds p/m^2 & relative scale)
    auto_moderate_sqm: float = 0.50
    auto_high_sqm: float = 1.40
    auto_critical_sqm: float = 2.50
    auto_rel_moderate: float = 0.45
    auto_rel_high: float = 0.72
    auto_rel_critical: float = 0.95
    auto_hysteresis: float = 0.08
    auto_min_persist_s: float = 2.0
    auto_deescalate_s: float = 3.0
    auto_min_confidence: float = 0.30
    auto_ema_alpha: float = 0.30
    notifications_sound: bool = False
    notifications_min_severity: str = "moderate"
    risk_normal_max_pct: float = 35.0     # [0, 35)  -> NORMAL
    risk_low_max_pct: float = 55.0        # [35, 55) -> LOW
    risk_medium_max_pct: float = 75.0     # [55, 75) -> MEDIUM
    risk_high_max_pct: float = 90.0       # [75, 90) -> HIGH; >= 90 -> CRITICAL
    risk_hysteresis_pct: float = 5.0      # downward margin before stepping risk level down
    risk_confirm_frames: int = 5          # consecutive frames needed before escalating risk/alert
    risk_deescalate_frames: int = 4       # consecutive frames needed before stepping down risk
    abnormal_min_count: int = 5           # min people in zone before movement anomaly is evaluated
    abnormal_flow_thresh: float = 0.45    # minimum sustained movement cue before warning
    # Secondary motion/behaviour weights & thresholds
    risk_w_density: float = 0.60
    risk_w_rise: float = 0.25
    risk_w_flow_mag: float = 0.35
    risk_w_flow_entropy: float = 0.30
    risk_w_track_run: float = 0.25
    risk_w_track_dwell: float = 0.15
    risk_w_track_turn: float = 0.15
    risk_med_thresh: float = 0.5
    risk_high_thresh: float = 0.8


CONFIG = Config()
