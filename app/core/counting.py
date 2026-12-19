"""Crowd counting backends: YOLO, Tiled YOLO, DM-Count density, and Auto."""
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
import logging
from pathlib import Path
import cv2
import numpy as np
from app.core.detector import PersonTracker, Track, generate_tiles
from app.core.zones import ZoneMap

logger = logging.getLogger("crowd_sense.counting")

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def build_zone_masks(zone_map: ZoneMap, height: int, width: int) -> dict[str, np.ndarray]:
    """Rasterize normalized ZoneMap polygons into boolean masks of shape (height, width)."""
    masks: dict[str, np.ndarray] = {}
    for name, poly in zone_map.zones.items():
        mask = np.zeros((height, width), dtype=np.uint8)
        pts = np.array([(int(round(px * width)), int(round(py * height))) for px, py in poly], dtype=np.int32)
        if len(pts) >= 3:
            cv2.fillPoly(mask, [pts], 1)
        masks[name] = mask.astype(bool)
    return masks


def sum_density_by_zone(
    density: np.ndarray,
    zone_map: ZoneMap,
    masks: dict[str, np.ndarray] | None = None,
) -> dict[str, float]:
    """Sum density-map values inside each zone polygon."""
    h, w = density.shape[:2]
    zone_masks = masks if masks is not None else build_zone_masks(zone_map, h, w)
    return {name: float(density[mask].sum()) if mask.any() else 0.0 for name, mask in zone_masks.items()}


def resize_preserving_sum(density: np.ndarray, target_height: int, target_width: int) -> np.ndarray:
    """Resize a 2D density map to (target_height, target_width) while preserving its total sum."""
    d = np.asarray(density, dtype=np.float32)
    if d.shape == (target_height, target_width):
        return np.maximum(d, 0.0)
    total = float(np.maximum(d, 0.0).sum())
    resized = cv2.resize(np.maximum(d, 0.0), (target_width, target_height), interpolation=cv2.INTER_LINEAR)
    new_total = float(resized.sum())
    if total > 0.0 and new_total > 0.0:
        resized *= total / new_total
    return resized


def tile_and_stitch_density(
    frame: np.ndarray,
    infer_tile: Callable[[np.ndarray], np.ndarray],
    tile_size: int = 640,
    overlap: float = 0.2,
) -> np.ndarray:
    """Run density inference over overlapping tiles and average overlapping regions into (H, W)."""
    h, w = frame.shape[:2]
    tiles = generate_tiles(w, h, tile_size=tile_size, overlap=overlap)
    accum = np.zeros((h, w), dtype=np.float32)
    weights = np.zeros((h, w), dtype=np.float32)

    for x1, y1, x2, y2 in tiles:
        crop = frame[y1:y2, x1:x2]
        tile_density = infer_tile(crop)
        tile_full = resize_preserving_sum(tile_density, y2 - y1, x2 - x1)
        accum[y1:y2, x1:x2] += tile_full
        weights[y1:y2, x1:x2] += 1.0

    return accum / np.maximum(weights, 1.0)


class CountBackend(ABC):
    """Interface for zone crowd counting backends."""

    last_density: np.ndarray | None = None

    @abstractmethod
    def count_zones(
        self,
        frame: np.ndarray,
        zone_map: ZoneMap,
        tracks: Sequence[Track] | None = None,
    ) -> dict[str, float]:
        """Return estimated people count per zone for frame."""

    def density_map(self, frame: np.ndarray) -> np.ndarray | None:
        """Optionally return a full-frame density map of shape (H, W), or None."""
        return None


class _DetectorCountBackend(CountBackend):
    """Shared detector-based counting using track feet points."""

    def __init__(self, tracker: PersonTracker) -> None:
        self.tracker = tracker

    def count_zones(
        self,
        frame: np.ndarray,
        zone_map: ZoneMap,
        tracks: Sequence[Track] | None = None,
    ) -> dict[str, float]:
        active = self.tracker(frame) if tracks is None else tracks
        h, w = frame.shape[:2]
        counts = zone_map.count_tracks(active, w, h)
        return {z: float(c) for z, c in counts.items()}


class YoloBackend(_DetectorCountBackend):
    """Single-frame YOLO detection counter."""

    def __init__(
        self,
        tracker: PersonTracker | None = None,
        model_path: str = "yolov8m.pt",
        conf: float = 0.25,
        person_class: int = 0,
        imgsz: int = 640,
        min_box_height: float = 20.0,
        create_conf: float | None = None,
        min_hits: int = 2,
        max_box_age_ms: float = 700.0,
        device: str = "auto",
    ) -> None:
        self.min_hits = int(min_hits)
        self.max_box_age_ms = float(max_box_age_ms)
        if tracker is None:
            tracker = PersonTracker(
                model_path,
                conf=conf,
                person_class=person_class,
                imgsz=imgsz,
                tiling=False,
                min_box_height=min_box_height,
                create_conf=create_conf,
                device=device,
            )
        super().__init__(tracker)


class TiledYoloBackend(_DetectorCountBackend):
    """Tiled YOLO + full-frame + NMS/IoMin detection counter."""

    def __init__(
        self,
        tracker: PersonTracker | None = None,
        model_path: str = "yolov8m.pt",
        conf: float = 0.25,
        person_class: int = 0,
        imgsz: int = 640,
        tile_size: int = 960,
        tile_overlap: float = 0.2,
        tile_nms_iou: float = 0.45,
        tile_iomin_thresh: float = 0.7,
        tile_border_margin: float = 2.0,
        min_box_height: float = 20.0,
        auto_median_height: float = 120.0,
        create_conf: float | None = None,
        min_hits: int = 2,
        max_box_age_ms: float = 700.0,
        device: str = "auto",
    ) -> None:
        self.min_hits = int(min_hits)
        self.max_box_age_ms = float(max_box_age_ms)
        if tracker is None:
            tracker = PersonTracker(
                model_path,
                conf=conf,
                person_class=person_class,
                imgsz=imgsz,
                tiling=True,
                tile_size=tile_size,
                tile_overlap=tile_overlap,
                tile_nms_iou=tile_nms_iou,
                tile_iomin_thresh=tile_iomin_thresh,
                tile_border_margin=tile_border_margin,
                min_box_height=min_box_height,
                auto_median_height=auto_median_height,
                create_conf=create_conf,
                device=device,
            )
        super().__init__(tracker)


class DMCountBackend(CountBackend):
    """DM-Count VGG19 density estimation backend with tiled inference and frame caching."""

    def __init__(
        self,
        weights_path: str | Path,
        every_n_frames: int = 10,
        tile_size: int = 640,
        tile_overlap: float = 0.2,
        model=None,
        device=None,
        create_conf: float | None = None,
        min_hits: int = 2,
        max_box_age_ms: float = 700.0,
    ) -> None:
        import torch
        from app.core.dmcount_model import vgg19

        self.weights_path = Path(weights_path)
        self.every_n_frames = max(1, int(every_n_frames))
        self.tile_size = int(tile_size)
        self.tile_overlap = float(tile_overlap)
        self.create_conf = create_conf
        self.min_hits = int(min_hits)
        self.max_box_age_ms = float(max_box_age_ms)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model if model is not None else vgg19(self.weights_path, device=self.device)
        self.model.eval()

        self._torch = torch
        self._frame_idx = 0
        self.last_density: np.ndarray | None = None
        self._mask_shape: tuple[int, int] | None = None
        self._masks: dict[str, np.ndarray] = {}

    def _infer_tile(self, bgr_crop: np.ndarray) -> np.ndarray:
        th, tw = bgr_crop.shape[:2]
        pad_h = (16 - th % 16) % 16
        pad_w = (16 - tw % 16) % 16
        if pad_h or pad_w:
            bgr_crop = cv2.copyMakeBorder(bgr_crop, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)

        rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm = (rgb - _IMAGENET_MEAN) / _IMAGENET_STD
        tensor = self._torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0).to(self.device)

        with self._torch.no_grad():
            mu, _ = self.model(tensor)
        out = mu.squeeze(0).squeeze(0).detach().cpu().numpy().astype(np.float32)

        if pad_h or pad_w:
            ph, pw = bgr_crop.shape[:2]
            out_h = max(1, int(round(out.shape[0] * th / ph)))
            out_w = max(1, int(round(out.shape[1] * tw / pw)))
            out = out[:out_h, :out_w]
        return np.maximum(out, 0.0)

    def density_map(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        idx = self._frame_idx
        self._frame_idx += 1

        need_refresh = (
            self.last_density is None
            or self.last_density.shape != (h, w)
            or (idx % self.every_n_frames == 0)
        )
        if need_refresh:
            self.last_density = tile_and_stitch_density(
                frame,
                self._infer_tile,
                tile_size=self.tile_size,
                overlap=self.tile_overlap,
            )
        assert self.last_density is not None
        return self.last_density

    def count_zones(
        self,
        frame: np.ndarray,
        zone_map: ZoneMap,
        tracks: Sequence[Track] | None = None,
    ) -> dict[str, float]:
        dmap = self.density_map(frame)
        h, w = dmap.shape[:2]
        if self._mask_shape != (h, w):
            self._mask_shape = (h, w)
            self._masks = build_zone_masks(zone_map, h, w)
        return sum_density_by_zone(dmap, zone_map, masks=self._masks)


class AutoCountBackend(CountBackend):
    """Uses YOLO normally and switches to DMCountBackend when a zone exceeds threshold."""

    def __init__(
        self,
        yolo: CountBackend,
        dmcount: CountBackend | None,
        threshold: float = 20.0,
    ) -> None:
        self.yolo = yolo
        self.dmcount = dmcount
        self.threshold = float(threshold)
        self.last_density: np.ndarray | None = None

    def density_map(self, frame: np.ndarray) -> np.ndarray | None:
        return self.last_density

    def count_zones(
        self,
        frame: np.ndarray,
        zone_map: ZoneMap,
        tracks: Sequence[Track] | None = None,
    ) -> dict[str, float]:
        yolo_counts = self.yolo.count_zones(frame, zone_map, tracks=tracks)
        if self.dmcount is not None and any(c > self.threshold for c in yolo_counts.values()):
            counts = self.dmcount.count_zones(frame, zone_map)
            self.last_density = self.dmcount.last_density
            return counts
        self.last_density = None
        return yolo_counts


def build_counting_backend(
    mode: str,
    tracker: PersonTracker | None = None,
    weights_path: str | Path = "models/dmcount_qnrf.pth",
    density_every_n: int = 10,
    auto_threshold: float = 20.0,
    dmcount_tile_size: int = 640,
    dmcount_tile_overlap: float = 0.2,
    model_path: str = "yolov8m.pt",
    conf: float = 0.25,
    person_class: int = 0,
    imgsz: int = 640,
    tile_size: int = 960,
    tile_overlap: float = 0.2,
    tile_nms_iou: float = 0.45,
    tile_iomin_thresh: float = 0.7,
    tile_border_margin: float = 2.0,
    min_box_height: float = 20.0,
    auto_median_height: float = 120.0,
    create_conf: float | None = None,
    min_hits: int = 2,
    max_box_age_ms: float = 700.0,
    device: str = "auto",
) -> CountBackend:
    """Factory creating the configured counting backend ('yolo' | 'tiled' | 'dmcount' | 'auto')."""
    from app.core.gpu import resolve_device
    import torch

    resolved_dev = resolve_device(device)
    key = mode.lower().strip()
    if key == "yolo":
        return YoloBackend(
            tracker=tracker,
            model_path=model_path,
            conf=conf,
            person_class=person_class,
            imgsz=imgsz,
            min_box_height=min_box_height,
            create_conf=create_conf,
            min_hits=min_hits,
            max_box_age_ms=max_box_age_ms,
            device=resolved_dev,
        )
    if key == "tiled":
        return TiledYoloBackend(
            tracker=tracker,
            model_path=model_path,
            conf=conf,
            person_class=person_class,
            imgsz=imgsz,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
            tile_nms_iou=tile_nms_iou,
            tile_iomin_thresh=tile_iomin_thresh,
            tile_border_margin=tile_border_margin,
            min_box_height=min_box_height,
            auto_median_height=auto_median_height,
            create_conf=create_conf,
            min_hits=min_hits,
            max_box_age_ms=max_box_age_ms,
            device=resolved_dev,
        )
    if key == "dmcount":
        return DMCountBackend(
            weights_path=weights_path,
            every_n_frames=density_every_n,
            tile_size=dmcount_tile_size,
            tile_overlap=dmcount_tile_overlap,
            device=torch.device(resolved_dev),
            create_conf=create_conf,
            min_hits=min_hits,
            max_box_age_ms=max_box_age_ms,
        )
    if key == "auto":
        yolo = YoloBackend(
            tracker=tracker,
            model_path=model_path,
            conf=conf,
            person_class=person_class,
            imgsz=imgsz,
            min_box_height=min_box_height,
            create_conf=create_conf,
            min_hits=min_hits,
            max_box_age_ms=max_box_age_ms,
            device=resolved_dev,
        )
        wpath = Path(weights_path)
        dm = None
        if wpath.is_file():
            dm = DMCountBackend(
                weights_path=wpath,
                every_n_frames=density_every_n,
                tile_size=dmcount_tile_size,
                tile_overlap=dmcount_tile_overlap,
                device=torch.device(resolved_dev),
                create_conf=create_conf,
                min_hits=min_hits,
                max_box_age_ms=max_box_age_ms,
            )
        else:
            logger.warning("DM-Count weights not found at %s; 'auto' mode using YOLO only.", wpath)
        return AutoCountBackend(yolo=yolo, dmcount=dm, threshold=auto_threshold)
    raise ValueError(f"Unknown counting_backend: {mode!r}")
