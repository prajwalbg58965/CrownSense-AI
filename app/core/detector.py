from collections.abc import Sequence
from dataclasses import dataclass
from types import SimpleNamespace
import cv2
import numpy as np


@dataclass
class Track:
    id: int
    cx: float
    cy: float
    box: tuple[int, int, int, int]
    conf: float = 1.0
    age_ms: float = 0.0
    state: str = "matched"  # new | matched | coasting


class Detections:
    """Lightweight NumPy-backed detections compatible with Ultralytics BYTETracker."""

    def __init__(self, xyxy: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32).reshape(-1)
        self.cls = np.asarray(cls, dtype=np.float32).reshape(-1)

    @property
    def xywh(self) -> np.ndarray:
        if len(self.xyxy) == 0:
            return np.empty((0, 4), dtype=np.float32)
        out = np.empty_like(self.xyxy)
        out[:, 0] = (self.xyxy[:, 0] + self.xyxy[:, 2]) * 0.5
        out[:, 1] = (self.xyxy[:, 1] + self.xyxy[:, 3]) * 0.5
        out[:, 2] = self.xyxy[:, 2] - self.xyxy[:, 0]
        out[:, 3] = self.xyxy[:, 3] - self.xyxy[:, 1]
        return out

    def __len__(self) -> int:
        return len(self.xyxy)

    def __getitem__(self, idx) -> "Detections":
        return Detections(self.xyxy[idx], self.conf[idx], self.cls[idx])


def normalize_tiling_mode(mode: bool | str) -> str:
    """Normalize bool or string tiling mode into 'off', 'on', or 'auto'."""
    if isinstance(mode, bool):
        return "on" if mode else "off"
    key = str(mode).strip().lower()
    if key in ("on", "true", "1"):
        return "on"
    if key in ("off", "false", "0"):
        return "off"
    if key == "auto":
        return "auto"
    raise ValueError(f"Unknown tiling mode: {mode!r}")


def _axis_starts(total: int, size: int, step: int) -> list[int]:
    if total <= size:
        return [0]
    starts = list(range(0, total - size + 1, step))
    last = total - size
    if starts[-1] != last:
        starts.append(last)
    return starts


def generate_tiles(
    width: int,
    height: int,
    tile_size: int = 960,
    overlap: float = 0.2,
) -> list[tuple[int, int, int, int]]:
    """Return overlapping (x1, y1, x2, y2) tiles covering a (width, height) frame."""
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")
    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    if not 0.0 <= overlap < 1.0:
        raise ValueError("overlap must be in [0.0, 1.0)")

    step = max(1, int(round(tile_size * (1.0 - overlap))))
    xs = _axis_starts(width, tile_size, step)
    ys = _axis_starts(height, tile_size, step)
    return [
        (x, y, min(width, x + tile_size), min(height, y + tile_size))
        for y in ys
        for x in xs
    ]


def shift_boxes(boxes: np.ndarray, offset_x: int, offset_y: int) -> np.ndarray:
    """Shift (N, 4) xyxy boxes from tile coordinates into full-frame coordinates."""
    arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    if len(arr) > 0:
        arr[:, [0, 2]] += offset_x
        arr[:, [1, 3]] += offset_y
    return arr


def downscale_frame(frame: np.ndarray, max_width: int) -> np.ndarray:
    """Downscale frame to max_width preserving aspect ratio if wider than max_width."""
    h, w = frame.shape[:2]
    if max_width <= 0 or w <= max_width:
        return frame
    new_h = max(1, int(round(h * max_width / w)))
    return cv2.resize(frame, (max_width, new_h), interpolation=cv2.INTER_AREA)


def scale_boxes(
    boxes: np.ndarray,
    src_size: tuple[int, int],
    dst_size: tuple[int, int],
) -> np.ndarray:
    """Scale (N, 4) xyxy boxes from src_size (w, h) to dst_size (w, h)."""
    arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4).copy()
    src_w, src_h = src_size
    dst_w, dst_h = dst_size
    if len(arr) == 0 or src_w <= 0 or src_h <= 0 or (src_w == dst_w and src_h == dst_h):
        return arr
    sx = dst_w / float(src_w)
    sy = dst_h / float(src_h)
    arr[:, [0, 2]] *= sx
    arr[:, [1, 3]] *= sy
    return arr


def scale_tracks(
    tracks: Sequence[Track],
    src_size: tuple[int, int],
    dst_size: tuple[int, int],
) -> list[Track]:
    """Scale Track boxes and feet points from src_size (w, h) to dst_size (w, h)."""
    src_w, src_h = src_size
    dst_w, dst_h = dst_size
    if not tracks or src_w <= 0 or src_h <= 0 or (src_w == dst_w and src_h == dst_h):
        return list(tracks)
    sx = dst_w / float(src_w)
    sy = dst_h / float(src_h)
    out: list[Track] = []
    for t in tracks:
        x1, y1, x2, y2 = t.box
        out.append(
            Track(
                id=t.id,
                cx=t.cx * sx,
                cy=t.cy * sy,
                box=(
                    int(round(x1 * sx)),
                    int(round(y1 * sy)),
                    int(round(x2 * sx)),
                    int(round(y2 * sy)),
                ),
                conf=t.conf,
                age_ms=t.age_ms,
                state=t.state,
            )
        )
    return out


@dataclass
class _TrackEntry:
    track: Track
    hits: int = 1
    missed: int = 0


class TrackFilter:
    """Confirms tracks after min_hits, deduplicates IDs/boxes, and expires unconfirmed/stale tracks."""

    def __init__(
        self,
        min_hits: int = 2,
        create_conf: float = 0.35,
        max_missed: int = 1,
        duplicate_iou_thresh: float = 0.65,
        duplicate_iomin_thresh: float = 0.70,
    ) -> None:
        self.min_hits = max(1, int(min_hits))
        self.create_conf = float(create_conf)
        self.max_missed = max(0, int(max_missed))
        self.duplicate_iou_thresh = float(duplicate_iou_thresh)
        self.duplicate_iomin_thresh = float(duplicate_iomin_thresh)
        self._states: dict[int, _TrackEntry] = {}

    def reset(self) -> None:
        self._states.clear()

    @staticmethod
    def _box_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> tuple[float, float]:
        ix1 = max(a[0], b[0])
        iy1 = max(a[1], b[1])
        ix2 = min(a[2], b[2])
        iy2 = min(a[3], b[3])
        iw = max(0, ix2 - ix1)
        ih = max(0, iy2 - iy1)
        inter = iw * ih
        if inter <= 0:
            return 0.0, 0.0
        area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
        area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
        union = area_a + area_b - inter
        min_area = min(area_a, area_b)
        iou = float(inter) / float(union) if union > 0 else 0.0
        iomin = float(inter) / float(min_area) if min_area > 0 else 0.0
        return iou, iomin

    def _is_duplicate(self, a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
        iou, iomin = self._box_overlap(a, b)
        return iou >= self.duplicate_iou_thresh or iomin >= self.duplicate_iomin_thresh

    def _select_unique(self, max_allowed_missed: int) -> list[Track]:
        eligible = [
            st for st in self._states.values()
            if st.hits >= self.min_hits and st.missed <= max_allowed_missed
        ]
        eligible.sort(
            key=lambda st: (st.missed == 0, st.hits, st.track.conf),
            reverse=True,
        )
        kept: list[_TrackEntry] = []
        for st in eligible:
            if any(self._is_duplicate(st.track.box, other.track.box) for other in kept):
                continue
            kept.append(st)

        out: list[Track] = []
        for st in kept:
            label = "new" if (st.missed == 0 and st.hits == self.min_hits) else (
                "matched" if st.missed == 0 else "prev"
            )
            t = st.track
            out.append(
                Track(
                    id=t.id,
                    cx=t.cx,
                    cy=t.cy,
                    box=t.box,
                    conf=t.conf,
                    age_ms=0.0,
                    state=label,
                )
            )
        return out

    def active_tracks(self) -> list[Track]:
        """Return confirmed unique tracks matched in the current or previous detection frame."""
        return self._select_unique(self.max_missed)

    def counted_tracks(self) -> list[Track]:
        """Return confirmed unique tracks matched strictly in the current detection frame."""
        return self._select_unique(0)

    def update(self, tracks: Sequence[Track]) -> list[Track]:
        """Update with latest detection tracks; deduplicate IDs and drop unconfirmed FPs."""
        dedup_by_id: dict[int, Track] = {}
        for t in tracks:
            prev_t = dedup_by_id.get(t.id)
            if prev_t is None or t.conf > prev_t.conf:
                dedup_by_id[t.id] = t
        unique_tracks = list(dedup_by_id.values())

        matched_ids = set(dedup_by_id.keys())
        for tid in list(self._states):
            if tid not in matched_ids:
                st = self._states[tid]
                if st.hits < self.min_hits:
                    del self._states[tid]
                    continue
                st.missed += 1
                if st.missed > self.max_missed:
                    del self._states[tid]

        for t in unique_tracks:
            prev = self._states.get(t.id)
            if prev is None:
                if t.conf < self.create_conf:
                    continue
                self._states[t.id] = _TrackEntry(track=t, hits=1, missed=0)
            else:
                self._states[t.id] = _TrackEntry(track=t, hits=prev.hits + 1, missed=0)

        return self.active_tracks()


def filter_min_height(
    boxes: np.ndarray,
    scores: np.ndarray,
    min_height: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop detections whose box height is below min_height."""
    arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    sc = np.asarray(scores, dtype=np.float32).reshape(-1)
    if len(arr) == 0 or min_height <= 0:
        return arr, sc
    keep = (arr[:, 3] - arr[:, 1]) >= float(min_height)
    return arr[keep], sc[keep]


def filter_valid_person_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    min_height: float = 0.0,
    min_width: float = 0.0,
    max_aspect_ratio: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop degenerate, tiny, or unnaturally wide horizontal fragments (e.g. shoes, flat bags, banners)."""
    arr, sc = filter_min_height(boxes, scores, min_height)
    if len(arr) == 0:
        return arr, sc
    widths = arr[:, 2] - arr[:, 0]
    heights = np.maximum(arr[:, 3] - arr[:, 1], 1e-3)
    keep = np.ones(len(arr), dtype=bool)
    if min_width > 0:
        keep &= widths >= float(min_width)
    if max_aspect_ratio > 0:
        # Restrict extreme width/height ratio on smaller candidates so foreground pairs/crops are preserved.
        keep &= (heights >= 100.0) | ((widths / heights) <= float(max_aspect_ratio))
    return arr[keep], sc[keep]


def filter_interior_border_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    tile: tuple[int, int, int, int],
    frame_size: tuple[int, int],
    margin: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop tile-local boxes touching an interior tile edge (unless also the frame edge)."""
    arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    sc = np.asarray(scores, dtype=np.float32).reshape(-1)
    if len(arr) == 0:
        return arr, sc

    tx1, ty1, tx2, ty2 = tile
    fw, fh = frame_size
    tw, th = tx2 - tx1, ty2 - ty1
    keep = np.ones(len(arr), dtype=bool)

    if tx1 > 0:
        keep &= arr[:, 0] > margin
    if ty1 > 0:
        keep &= arr[:, 1] > margin
    if tx2 < fw:
        keep &= arr[:, 2] < (tw - margin)
    if ty2 < fh:
        keep &= arr[:, 3] < (th - margin)

    return arr[keep], sc[keep]


def nms_boxes(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> np.ndarray:
    """Return indices of boxes kept after greedy IoU non-maximum suppression."""
    arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    sc = np.asarray(scores, dtype=np.float32).reshape(-1)
    if len(arr) == 0:
        return np.empty((0,), dtype=np.int64)

    x1, y1, x2, y2 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = sc.argsort()[::-1]
    keep: list[int] = []

    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = rest[iou <= iou_thresh]

    return np.asarray(keep, dtype=np.int64)


def suppress_contained_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    iomin_thresh: float = 0.7,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove any box whose intersection/self-area exceeds iomin_thresh with a larger, >=conf box."""
    arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    sc = np.asarray(scores, dtype=np.float32).reshape(-1)
    if len(arr) <= 1:
        return arr, sc

    x1, y1, x2, y2 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    keep = np.ones(len(arr), dtype=bool)

    for i in range(len(arr)):
        if areas[i] <= 0.0:
            keep[i] = False
            continue
        larger_and_confident = (areas > areas[i]) & (sc >= sc[i])
        if not larger_and_confident.any():
            continue
        xx1 = np.maximum(x1[i], x1[larger_and_confident])
        yy1 = np.maximum(y1[i], y1[larger_and_confident])
        xx2 = np.minimum(x2[i], x2[larger_and_confident])
        yy2 = np.minimum(y2[i], y2[larger_and_confident])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        if np.any((inter / areas[i]) > iomin_thresh):
            keep[i] = False

    return arr[keep], sc[keep]


def merge_detections(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_thresh: float = 0.45,
    iomin_thresh: float = 0.7,
    min_height: float = 0.0,
    min_width: float = 0.0,
    max_aspect_ratio: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Filter invalid/tiny boxes, run standard NMS, then remove partial boxes contained inside larger ones."""
    arr, sc = filter_valid_person_boxes(
        boxes,
        scores,
        min_height=min_height,
        min_width=min_width,
        max_aspect_ratio=max_aspect_ratio,
    )
    if len(arr) == 0:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)
    keep = nms_boxes(arr, sc, iou_thresh)
    return suppress_contained_boxes(arr[keep], sc[keep], iomin_thresh=iomin_thresh)


def should_skip_tiling(boxes: np.ndarray, median_height_thresh: float = 120.0) -> bool:
    """Return True when full-frame detections are large enough (median height > threshold) to skip tiling."""
    arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    if len(arr) == 0:
        return False
    heights = arr[:, 3] - arr[:, 1]
    return float(np.median(heights)) > float(median_height_thresh)


def create_byte_tracker(
    conf: float,
    create_conf: float | None = None,
    track_buffer: int = 45,
    match_thresh: float = 0.85,
):
    """Instantiate Ultralytics BYTETracker tuned so detections at `conf` can start and recover tracks."""
    from ultralytics.trackers.byte_tracker import BYTETracker

    high = min(0.25, float(conf))
    low = min(0.1, float(conf) * 0.5)
    new_thresh = max(high, float(create_conf)) if create_conf is not None else high
    args = SimpleNamespace(
        track_high_thresh=high,
        track_low_thresh=low,
        new_track_thresh=new_thresh,
        track_buffer=max(1, int(track_buffer)),
        match_thresh=float(match_thresh),
        fuse_score=conf >= 0.25,
    )
    return BYTETracker(args)


def tracks_from_byte_tracker(
    byte_tracker,
    boxes: np.ndarray,
    scores: np.ndarray,
    cls_id: int,
    frame: np.ndarray | None = None,
) -> list[Track]:
    """Update BYTETracker with merged detections and return Track instances."""
    arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    sc = np.asarray(scores, dtype=np.float32).reshape(-1)
    cls_arr = np.full((len(arr),), float(cls_id), dtype=np.float32)
    tracked = byte_tracker.update(Detections(arr, sc, cls_arr), frame)
    out: list[Track] = []
    for row in tracked:
        x1, y1, x2, y2 = map(int, row[:4])
        tid = int(row[4])
        det_conf = float(row[5]) if len(row) > 5 else 1.0
        out.append(Track(tid, (x1 + x2) / 2, float(y2), (x1, y1, x2, y2), conf=det_conf))
    return out


class PersonTracker:
    """YOLO detection (high-res full-frame, batched SAHI, or scheduled auto) + unified ByteTrack tracking."""

    def __init__(
        self,
        model_path: str,
        conf: float = 0.25,
        person_class: int = 0,
        imgsz: int = 1280,
        tiling: bool | str = False,
        tile_size: int = 640,
        tile_overlap: float = 0.25,
        tile_nms_iou: float = 0.50,
        tile_iomin_thresh: float = 0.70,
        tile_border_margin: float = 2.0,
        min_box_height: float = 14.0,
        auto_median_height: float = 120.0,
        create_conf: float | None = None,
        device: str = "auto",
        iou: float = 0.55,
        use_half: bool = True,
        sahi_interval: int = 3,
        min_box_width: float = 0.0,
        max_box_aspect_ratio: float = 0.0,
        track_buffer: int = 45,
        track_match_thresh: float = 0.85,
    ) -> None:
        from ultralytics import YOLO
        from app.core.gpu import resolve_device

        self.device = resolve_device(device)
        self.model = YOLO(model_path)
        try:
            self.model.to(self.device)
        except Exception:
            pass
        self.conf = conf
        self.iou = iou
        self.use_half = bool(use_half) and str(self.device).startswith("cuda")
        self.create_conf = create_conf
        self.cls = person_class
        self.imgsz = imgsz
        self.tiling_mode = normalize_tiling_mode(tiling)
        self.tiling = self.tiling_mode != "off"
        self.tile_size = tile_size
        self.tile_overlap = tile_overlap
        self.tile_nms_iou = tile_nms_iou
        self.tile_iomin_thresh = tile_iomin_thresh
        self.tile_border_margin = tile_border_margin
        self.sahi_interval = max(1, int(sahi_interval))
        self.min_box_height = min_box_height
        self.min_box_width = min_box_width
        self.max_box_aspect_ratio = max_box_aspect_ratio
        self.auto_median_height = auto_median_height
        self.track_buffer = max(1, int(track_buffer))
        self.track_match_thresh = float(track_match_thresh)
        self._cycle_idx = 0
        self._byte_tracker = create_byte_tracker(
            conf,
            create_conf=create_conf,
            track_buffer=self.track_buffer,
            match_thresh=self.track_match_thresh,
        )
        self.last_diagnostics: dict = {
            "raw_count": 0,
            "raw_boxes": [],
            "raw_scores": [],
            "filtered_count": 0,
            "filtered_boxes": [],
            "filtered_scores": [],
            "active_track_ids": [],
            "lost_track_count": 0,
            "inference_res": f"{self.imgsz}x{self.imgsz}",
            "sahi_active": False,
            "tile_count": 0,
            "tiling_mode": self.tiling_mode,
            "detect_ms": 0.0,
        }
        self._warmup()

    def _predict_kwargs(self, imgsz: int, batch: int | None = None) -> dict:
        kwargs: dict = dict(
            classes=[self.cls],
            conf=self.conf,
            iou=float(getattr(self, "iou", 0.55)),
            imgsz=int(imgsz),
            verbose=False,
        )
        dev = getattr(self, "device", None)
        if dev is not None:
            kwargs["device"] = dev
        if getattr(self, "use_half", False):
            kwargs["half"] = True
        if batch is not None and batch > 1:
            kwargs["batch"] = batch
        return kwargs

    def _warmup(self) -> None:
        if not str(getattr(self, "device", "")).startswith("cuda"):
            return
        try:
            import torch

            torch.backends.cudnn.benchmark = True
            dummy = np.zeros((max(64, int(self.imgsz // 2)), max(64, int(self.imgsz // 2)), 3), dtype=np.uint8)
            self.model.predict(dummy, **self._predict_kwargs(self.imgsz))
            if self.tiling_mode != "off":
                tile_dummy = [np.zeros((self.tile_size, self.tile_size, 3), dtype=np.uint8) for _ in range(4)]
                self.model.predict(tile_dummy, **self._predict_kwargs(self.tile_size, batch=4))
        except Exception:
            pass

    def reset(self) -> None:
        """Reset tracker state when a video source loops back to frame 0 without reloading weights."""
        self._cycle_idx = 0
        self._byte_tracker = create_byte_tracker(
            self.conf,
            create_conf=getattr(self, "create_conf", None),
            track_buffer=int(getattr(self, "track_buffer", 45)),
            match_thresh=float(getattr(self, "track_match_thresh", 0.85)),
        )
        model = getattr(self, "model", None)
        predictor = getattr(model, "predictor", None) if model is not None else None
        if predictor is not None:
            trackers = getattr(predictor, "trackers", None)
            if trackers:
                for trk in trackers:
                    if hasattr(trk, "reset"):
                        trk.reset()
            else:
                model.predictor = None

    def _predict_full(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = self.model.predict(frame, **self._predict_kwargs(self.imgsz))[0]
        if r.boxes is None or len(r.boxes) == 0:
            return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32)
        return (
            r.boxes.xyxy.cpu().numpy().astype(np.float32, copy=False),
            r.boxes.conf.cpu().numpy().astype(np.float32, copy=False),
        )

    def _run_unified_detection(self, frame: np.ndarray) -> list[Track]:
        import time

        t0 = time.perf_counter()
        h, w = frame.shape[:2]
        full_boxes, full_scores = self._predict_full(frame)

        all_boxes: list[np.ndarray] = [full_boxes] if len(full_boxes) > 0 else []
        all_scores: list[np.ndarray] = [full_scores] if len(full_scores) > 0 else []

        cycle_idx = int(getattr(self, "_cycle_idx", 0))
        sahi_interval = max(1, int(getattr(self, "sahi_interval", 3)))
        self._cycle_idx = cycle_idx + 1

        if self.tiling_mode == "on":
            run_tiles = True
        elif self.tiling_mode == "auto":
            run_tiles = (
                (cycle_idx % sahi_interval) == 0
                and not should_skip_tiling(full_boxes, getattr(self, "auto_median_height", 120.0))
            )
        else:
            run_tiles = False

        tile_count = 0
        if run_tiles:
            tiles = generate_tiles(w, h, self.tile_size, self.tile_overlap)
            tile_count = len(tiles)
            crops = [frame[y1:y2, x1:x2] for x1, y1, x2, y2 in tiles]
            if crops:
                results = self.model.predict(crops, **self._predict_kwargs(self.tile_size, batch=len(crops)))
                for res, tile in zip(results, tiles):
                    if res.boxes is None or len(res.boxes) == 0:
                        continue
                    xyxy, scores = filter_interior_border_boxes(
                        res.boxes.xyxy.cpu().numpy(),
                        res.boxes.conf.cpu().numpy(),
                        tile=tile,
                        frame_size=(w, h),
                        margin=self.tile_border_margin,
                    )
                    xyxy, scores = filter_min_height(xyxy, scores, self.min_box_height)
                    if len(xyxy) > 0:
                        all_boxes.append(shift_boxes(xyxy, tile[0], tile[1]))
                        all_scores.append(scores)

        if all_boxes:
            raw_boxes = np.vstack(all_boxes).astype(np.float32, copy=False)
            raw_scores = np.concatenate(all_scores).astype(np.float32, copy=False)
            nms_iou = self.tile_nms_iou if run_tiles else float(getattr(self, "iou", 0.55))
            merged_boxes, merged_scores = merge_detections(
                raw_boxes,
                raw_scores,
                iou_thresh=nms_iou,
                iomin_thresh=self.tile_iomin_thresh,
                min_height=self.min_box_height,
                min_width=float(getattr(self, "min_box_width", 0.0)),
                max_aspect_ratio=float(getattr(self, "max_box_aspect_ratio", 0.0)),
            )
        else:
            raw_boxes = np.empty((0, 4), dtype=np.float32)
            raw_scores = np.empty((0,), dtype=np.float32)
            merged_boxes = np.empty((0, 4), dtype=np.float32)
            merged_scores = np.empty((0,), dtype=np.float32)

        bt = getattr(self, "_byte_tracker", None)
        if bt is None:
            bt = create_byte_tracker(
                self.conf,
                create_conf=getattr(self, "create_conf", None),
                track_buffer=int(getattr(self, "track_buffer", 45)),
                match_thresh=float(getattr(self, "track_match_thresh", 0.85)),
            )
            self._byte_tracker = bt

        tracks = tracks_from_byte_tracker(bt, merged_boxes, merged_scores, self.cls, frame)
        detect_ms = (time.perf_counter() - t0) * 1000.0
        lost_cnt = len(getattr(bt, "lost_stracks", []))

        self.last_diagnostics = {
            "raw_count": int(len(raw_boxes)),
            "raw_boxes": [[round(float(v), 1) for v in b] for b in raw_boxes],
            "raw_scores": [round(float(s), 3) for s in raw_scores],
            "filtered_count": int(len(merged_boxes)),
            "filtered_boxes": [[round(float(v), 1) for v in b] for b in merged_boxes],
            "filtered_scores": [round(float(s), 3) for s in merged_scores],
            "active_track_ids": [int(t.id) for t in tracks],
            "lost_track_count": int(lost_cnt),
            "inference_res": f"{self.imgsz}x{self.imgsz}" if not run_tiles else f"{self.imgsz}+{tile_count}x{self.tile_size}",
            "sahi_active": bool(run_tiles),
            "tile_count": int(tile_count),
            "tiling_mode": self.tiling_mode,
            "detect_ms": round(detect_ms, 2),
        }
        return tracks

    def _track_tiled(self, frame: np.ndarray) -> list[Track]:
        return self._run_unified_detection(frame)

    def __call__(self, frame: np.ndarray) -> list[Track]:
        return self._run_unified_detection(frame)
