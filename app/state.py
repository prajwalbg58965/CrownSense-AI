from dataclasses import dataclass
from pathlib import Path
import threading
import numpy as np
from app.config import CONFIG
from app.core.calibration import CalibrationProfile, load_calibration, save_calibration, validate_calibration_payload
from app.core.detector import Track
from app.core.models import Alert, Risk
from app.core.storage import CrowdDatabase
from app.core.zones import ZoneSpec, load_zones, save_zones, validate_zone_spec


@dataclass
class FrameRenderData:
    raw_frame: np.ndarray
    heat_frame: np.ndarray
    zones_cfg: dict[str, list[tuple[float, float]]]
    counts: dict[str, float]
    tracks: list[Track]
    risks: dict[str, str]
    jpeg_quality: int
    flow_vectors: dict[str, tuple[float, float]] | None = None
    stream_width: int = 0
    max_box_age_ms: float = 700.0
    raw_boxes: list[list[float]] | None = None
    raw_scores: list[float] | None = None


class State:
    """Shared between the video loop and the API."""

    def __init__(
        self,
        zones_path: str | Path | None = None,
        calibration_path: str | Path | None = None,
        db_path: str | Path | None = None,
    ) -> None:
        self.lock = threading.Lock()
        self.zones_path = Path(zones_path) if zones_path else Path(CONFIG.zones_path)
        self.calibration_path = Path(calibration_path) if calibration_path else Path(CONFIG.calibration_path)
        self.db = CrowdDatabase(db_path if db_path else CONFIG.db_path)
        self.zone_specs: dict[str, ZoneSpec] = load_zones(
            self.zones_path, CONFIG.zones, None
        )
        self.calibration: CalibrationProfile = load_calibration(self.calibration_path)
        self.zones_version: int = 0
        self.calibration_version: int = 0
        self.config_version: int = 0
        self.requested_source: str | None = None
        self.source_seq: int = 0
        self.active_source_seq: int = 0
        self.source_error: str | None = None
        self.worker_active: bool = False
        self.zones: dict[str, dict] = {}
        self.hottest_zone: str | None = None
        self.alerts: list[Alert] = self.db.load_incidents(limit=200)
        self.fps: float = 0.0
        self.video_fps: float = 0.0
        self.detection_fps: float = 0.0
        self.inference_ms: float = 0.0
        self.stage_ms: dict[str, float] = {}
        self.stream_status: str = "live"
        self.stream_mode: str = "sync"
        self.camera_source: str = ""
        self.paused: bool = False
        self.backend: str = "yolo"
        self.gpu: dict = {
            "device": "cpu",
            "device_name": "CPU",
            "cuda_available": False,
            "using_gpu": False,
            "gpu_util_pct": None,
            "vram_used_mb": None,
            "vram_total_mb": None,
        }
        self.diagnostics: dict = {
            "raw_count": 0,
            "filtered_count": 0,
            "active_track_ids": [],
            "lost_track_count": 0,
            "inference_res": f"{CONFIG.imgsz}x{CONFIG.imgsz}",
            "sahi_active": False,
            "tile_count": 0,
            "tiling_mode": CONFIG.tiling,
            "detect_ms": 0.0,
            "mean_raw_conf": 0.0,
            "min_raw_conf": 0.0,
            "max_raw_conf": 0.0,
        }
        self.zone_limit: int = CONFIG.zone_limit
        self.frame_jpg: bytes | None = None
        self.frame_seq: int = 0
        self.render_data: FrameRenderData | None = None

    def set_stream_status(self, status: str) -> None:
        with self.lock:
            self.stream_status = status

    def set_paused(self, paused: bool) -> bool:
        with self.lock:
            self.paused = bool(paused)
            if self.paused and self.stream_status == "live":
                self.stream_status = "paused"
            elif (not self.paused) and self.stream_status == "paused":
                self.stream_status = "live"
            return self.paused

    def is_paused(self) -> bool:
        with self.lock:
            return self.paused

    def get_zones_list(self) -> list[dict]:
        with self.lock:
            return [
                {
                    "name": s.name,
                    "polygon": [[x, y] for x, y in s.polygon],
                    "limit": s.limit,
                    "capacity": s.limit,
                    "area_sqm": s.area_sqm,
                }
                for s in self.zone_specs.values()
            ]

    def get_zones_snapshot(self) -> tuple[dict[str, ZoneSpec], int]:
        with self.lock:
            return dict(self.zone_specs), self.zones_version

    def add_zone(
        self,
        name: str,
        polygon: list[list[float]],
        limit: int | None = None,
        area_sqm: float | None = None,
    ) -> dict:
        with self.lock:
            spec = validate_zone_spec(
                name, polygon, limit, existing_names=self.zone_specs.keys()
            )
            if area_sqm is not None:
                if float(area_sqm) <= 0:
                    raise ValueError("Zone physical area (m^2) must be > 0.")
                spec = ZoneSpec(name=spec.name, polygon=spec.polygon, limit=spec.limit, area_sqm=float(area_sqm))
            self.zone_specs[spec.name] = spec
            save_zones(self.zones_path, self.zone_specs)
            self.zones_version += 1
            return {
                "name": spec.name,
                "polygon": [[x, y] for x, y in spec.polygon],
                "limit": spec.limit,
                "capacity": spec.limit,
                "area_sqm": spec.area_sqm,
            }

    def update_zone(
        self,
        name: str,
        polygon: list[list[float]] | None = None,
        limit: int | None = None,
        area_sqm: float | None = None,
        clear_area_sqm: bool = False,
    ) -> dict | None:
        with self.lock:
            existing = self.zone_specs.get(name)
            if existing is None:
                return None
            new_poly = polygon if polygon is not None else [[x, y] for x, y in existing.polygon]
            new_limit = limit if limit is not None else existing.limit
            validated = validate_zone_spec(name, new_poly, new_limit, existing_names=None)
            new_sqm = None if clear_area_sqm else (float(area_sqm) if area_sqm is not None else existing.area_sqm)
            if new_sqm is not None and new_sqm <= 0:
                raise ValueError("Zone physical area (m^2) must be > 0.")
            updated = ZoneSpec(
                name=validated.name,
                polygon=validated.polygon,
                limit=validated.limit,
                area_sqm=new_sqm,
            )
            self.zone_specs[name] = updated
            save_zones(self.zones_path, self.zone_specs)
            self.zones_version += 1
            return {
                "name": updated.name,
                "polygon": [[x, y] for x, y in updated.polygon],
                "limit": updated.limit,
                "capacity": updated.limit,
                "area_sqm": updated.area_sqm,
            }

    def bump_config_version(self) -> int:
        with self.lock:
            self.config_version += 1
            return self.config_version

    def get_config_version(self) -> int:
        with self.lock:
            return self.config_version

    def get_calibration_snapshot(self) -> tuple[CalibrationProfile, int]:
        with self.lock:
            return self.calibration, self.calibration_version

    def set_calibration(self, payload: dict) -> dict:
        prof = validate_calibration_payload(payload)
        with self.lock:
            if not prof.camera_source:
                prof.camera_source = self.camera_source
            self.calibration = prof
            save_calibration(self.calibration_path, prof)
            self.calibration_version += 1
            return prof.to_dict()

    def request_source(self, source: str) -> int:
        with self.lock:
            self.requested_source = str(source)
            self.source_seq += 1
            self.source_error = None
            return self.source_seq

    def pop_source_request(self, seen_seq: int) -> tuple[str | None, int]:
        with self.lock:
            if self.source_seq != seen_seq and self.requested_source is not None:
                return self.requested_source, self.source_seq
            return None, seen_seq

    def set_source_error(self, message: str | None, active_seq: int | None = None) -> None:
        with self.lock:
            self.source_error = message
            if message:
                self.stream_status = "error"
            if active_seq is not None:
                self.active_source_seq = max(self.active_source_seq, int(active_seq))

    def delete_zone(self, name: str) -> bool:
        with self.lock:
            if name not in self.zone_specs:
                return False
            del self.zone_specs[name]
            self.zones.pop(name, None)
            save_zones(self.zones_path, self.zone_specs)
            self.zones_version += 1
            return True

    def reload_zones_from_disk(self) -> None:
        with self.lock:
            self.zone_specs = load_zones(self.zones_path, CONFIG.zones, CONFIG.zone_limit)
            self.zones_version += 1

    def push_alert(self, a: Alert) -> None:
        with self.lock:
            next_id = (self.alerts[-1].id + 1) if self.alerts else 1
            a.id = max(next_id, len(self.alerts) + 1)
            self.alerts.append(a)
        try:
            self.db.upsert_incident(a)
        except Exception:
            pass

    def push_system_alert(self, source: str, message: str, risk: Risk = Risk.MODERATE) -> None:
        created: Alert | None = None
        with self.lock:
            for prev in reversed(self.alerts[-10:]):
                if prev.kind == "system" and prev.zone == source and prev.message == message and prev.status in ("pending", "acknowledged"):
                    return
            next_id = (self.alerts[-1].id + 1) if self.alerts else 1
            alert = Alert(
                kind="system",
                zone=source,
                message=message,
                risk=risk,
                reason=message,
            )
            alert.id = max(next_id, len(self.alerts) + 1)
            self.alerts.append(alert)
            created = alert
        if created is not None:
            try:
                self.db.upsert_incident(created)
            except Exception:
                pass

    def set_frame(
        self,
        jpg_bytes: bytes,
        render_data: FrameRenderData | None = None,
    ) -> None:
        with self.lock:
            self.frame_jpg = jpg_bytes
            self.render_data = render_data
            self.frame_seq += 1

    def get_frame(self) -> tuple[bytes | None, int]:
        with self.lock:
            return self.frame_jpg, self.frame_seq

    def get_render_snapshot(self) -> tuple[bytes | None, FrameRenderData | None, int]:
        with self.lock:
            return self.frame_jpg, self.render_data, self.frame_seq

    def get_alert_frame(self, alert_id: int) -> bytes | None:
        with self.lock:
            for a in self.alerts:
                if a.id == alert_id:
                    return a.frame_jpg
        return None

    def snapshot(self) -> dict:
        with self.lock:
            alerts_out = []
            for a in self.alerts[-200:]:
                item = {
                    "id": a.id,
                    "kind": a.kind,
                    "zone": a.zone,
                    "message": a.message,
                    "risk": a.risk.value,
                    "status": a.status,
                    "ts": a.ts,
                    "count": a.count,
                    "limit": a.limit,
                    "occupancy_pct": a.occupancy_pct,
                    "density_per_1k": a.density_per_1k,
                    "density_sqm": a.density_sqm,
                    "reason": a.reason,
                    "supporting_metrics": dict(a.supporting_metrics or {}),
                    "has_frame": a.frame_jpg is not None,
                }
                alerts_out.append(item)
            return {
                "zones": self.zones,
                "hottest_zone": self.hottest_zone,
                "alerts": alerts_out,
                "fps": round(self.fps, 1),
                "video_fps": round(self.video_fps, 1),
                "detection_fps": round(self.detection_fps, 1),
                "inference_ms": round(self.inference_ms, 1),
                "stage_ms": dict(self.stage_ms),
                "stream_status": self.stream_status,
                "stream_mode": self.stream_mode,
                "camera_source": self.camera_source,
                "paused": self.paused,
                "frame_seq": self.frame_seq,
                "source_seq": self.source_seq,
                "active_source_seq": self.active_source_seq,
                "source_error": self.source_error,
                "worker_active": self.worker_active,
                "backend": self.backend,
                "gpu": dict(self.gpu),
                "diagnostics": dict(self.diagnostics),
                "calibration": self.calibration.to_dict(),
                "zone_limit": self.zone_limit,
            }

    def set_status(self, alert_id: int, status: str) -> None:
        with self.lock:
            for a in self.alerts:
                if a.id == alert_id:
                    a.status = status
        try:
            self.db.update_incident_status(alert_id, status)
        except Exception:
            pass


STATE = State()
