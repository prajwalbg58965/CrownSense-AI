"""Ground-truth evaluation metrics for person detection accuracy benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence
import numpy as np


DEFAULT_SIZE_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("small", 0.0, 50.0),
    ("medium", 50.0, 110.0),
    ("large", 110.0, float("inf")),
)

SCENARIO_TAGS: tuple[str, ...] = (
    "crowded_background",
    "escalator_traffic",
    "central_gathering",
    "close_walkers",
    "partially_occluded",
    "foreground",
)


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix of shape (len(a), len(b)) for xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-6)
    return inter / union


def _box_iomin_to_gt(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Compute intersection over min(pred_area, gt_area) pairwise."""
    if len(pred) == 0 or len(gt) == 0:
        return np.zeros((len(pred), len(gt)), dtype=np.float32)
    ix1 = np.maximum(pred[:, None, 0], gt[None, :, 0])
    iy1 = np.maximum(pred[:, None, 1], gt[None, :, 1])
    ix2 = np.minimum(pred[:, None, 2], gt[None, :, 2])
    iy2 = np.minimum(pred[:, None, 3], gt[None, :, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_p = np.maximum(1.0, (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1]))
    area_g = np.maximum(1.0, (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1]))
    return inter / np.minimum(area_p[:, None], area_g[None, :])


def size_bucket(height: float) -> str:
    for name, lo, hi in DEFAULT_SIZE_BUCKETS:
        if lo <= height < hi:
            return name
    return "large"


def infer_scenario_tag(box: Sequence[float], frame_w: int = 1280, frame_h: int = 720, overlap_count: int = 0) -> str:
    """Classify a person box into a canonical surveillance scenario for reporting."""
    x1, y1, x2, y2 = [float(v) for v in box]
    cx = 0.5 * (x1 + x2) / max(frame_w, 1)
    cy = 0.5 * (y1 + y2) / max(frame_h, 1)
    h = max(0.0, y2 - y1) * (720.0 / max(frame_h, 1))
    if h >= 115.0 or cy >= 0.78:
        return "foreground"
    if cy < 0.25:
        return "crowded_background"
    if (cx < 0.30 and cy < 0.78) or (cx > 0.73 and cy < 0.78):
        return "escalator_traffic"
    if overlap_count >= 1 and h < 110.0:
        return "partially_occluded" if overlap_count >= 2 else "close_walkers"
    return "central_gathering"


@dataclass
class FrameEvaluation:
    frame_index: int
    gt_count: int
    pred_count: int
    tp: int
    missed: int
    fp: int
    duplicates: int
    matched_gt_indices: list[int]
    unmatched_gt_indices: list[int]
    unmatched_pred_indices: list[int]
    duplicate_pred_indices: list[int]


def evaluate_frame_detections(
    pred_boxes: np.ndarray | Sequence[Sequence[float]],
    gt_boxes: np.ndarray | Sequence[Sequence[float]],
    iou_thresh: float = 0.45,
    frame_index: int = 0,
    dup_iou_thresh: float = 0.30,
    dup_iomin_thresh: float = 0.55,
) -> FrameEvaluation:
    """Match predicted boxes 1-to-1 to GT boxes and identify missed, FP, and duplicate detections."""
    pb = np.asarray(pred_boxes, dtype=np.float32).reshape(-1, 4) if len(pred_boxes) else np.empty((0, 4), dtype=np.float32)
    gb = np.asarray(gt_boxes, dtype=np.float32).reshape(-1, 4) if len(gt_boxes) else np.empty((0, 4), dtype=np.float32)

    if len(pb) == 0 or len(gb) == 0:
        return FrameEvaluation(
            frame_index=frame_index,
            gt_count=len(gb),
            pred_count=len(pb),
            tp=0,
            missed=len(gb),
            fp=len(pb),
            duplicates=0,
            matched_gt_indices=[],
            unmatched_gt_indices=list(range(len(gb))),
            unmatched_pred_indices=list(range(len(pb))),
            duplicate_pred_indices=[],
        )

    iou = box_iou_matrix(pb, gb)
    iomin = _box_iomin_to_gt(pb, gb)

    # Greedy optimal matching sorted by highest IoU first.
    pairs: list[tuple[float, int, int]] = []
    for pi in range(len(pb)):
        for gi in range(len(gb)):
            v = float(iou[pi, gi])
            if v >= iou_thresh:
                pairs.append((v, pi, gi))
    pairs.sort(key=lambda t: t[0], reverse=True)

    matched_p: set[int] = set()
    matched_g: set[int] = set()
    for _, pi, gi in pairs:
        if pi in matched_p or gi in matched_g:
            continue
        matched_p.add(pi)
        matched_g.add(gi)

    # Identify extra unmatched predictions that overlap an already-matched GT box -> duplicates.
    dup_p: list[int] = []
    unmatched_p: list[int] = []
    for pi in range(len(pb)):
        if pi in matched_p:
            continue
        is_dup = False
        for gi in matched_g:
            if float(iou[pi, gi]) >= dup_iou_thresh or float(iomin[pi, gi]) >= dup_iomin_thresh:
                is_dup = True
                break
        if is_dup:
            dup_p.append(pi)
        unmatched_p.append(pi)

    matched_gt_list = sorted(matched_g)
    unmatched_gt_list = [gi for gi in range(len(gb)) if gi not in matched_g]
    return FrameEvaluation(
        frame_index=frame_index,
        gt_count=len(gb),
        pred_count=len(pb),
        tp=len(matched_gt_list),
        missed=len(unmatched_gt_list),
        fp=len(unmatched_p),
        duplicates=len(dup_p),
        matched_gt_indices=matched_gt_list,
        unmatched_gt_indices=unmatched_gt_list,
        unmatched_pred_indices=unmatched_p,
        duplicate_pred_indices=dup_p,
    )


def compute_detection_metrics(
    frames: Iterable[dict],
    iou_thresh: float = 0.45,
) -> dict:
    """Aggregate detection Precision, Recall, F1, size-bucket recall, and scenario recall.

    Each item in `frames` has:
      - frame_index: int
      - pred_boxes: array-like (N, 4)
      - gt_boxes: array-like (M, 4)
      - gt_scenarios: optional list[str] of length M
    """
    total_gt = 0
    total_pred = 0
    total_tp = 0
    total_missed = 0
    total_fp = 0
    total_dups = 0

    by_size = {name: {"gt": 0, "tp": 0, "recall": 0.0} for name, _, _ in DEFAULT_SIZE_BUCKETS}
    by_scenario: dict[str, dict[str, float | int]] = {}
    per_frame: list[dict] = []

    for item in frames:
        fidx = int(item.get("frame_index", 0))
        pb = np.asarray(item["pred_boxes"], dtype=np.float32).reshape(-1, 4) if len(item["pred_boxes"]) else np.empty((0, 4), dtype=np.float32)
        gb = np.asarray(item["gt_boxes"], dtype=np.float32).reshape(-1, 4) if len(item["gt_boxes"]) else np.empty((0, 4), dtype=np.float32)
        scenarios = list(item.get("gt_scenarios") or [])

        ev = evaluate_frame_detections(pb, gb, iou_thresh=iou_thresh, frame_index=fidx)
        total_gt += ev.gt_count
        total_pred += ev.pred_count
        total_tp += ev.tp
        total_missed += ev.missed
        total_fp += ev.fp
        total_dups += ev.duplicates

        matched_set = set(ev.matched_gt_indices)
        for gi, gbox in enumerate(gb):
            h = float(gbox[3] - gbox[1])
            bucket = size_bucket(h)
            by_size[bucket]["gt"] += 1
            if gi in matched_set:
                by_size[bucket]["tp"] += 1

            scen = scenarios[gi] if gi < len(scenarios) and scenarios[gi] else infer_scenario_tag(gbox)
            if scen not in by_scenario:
                by_scenario[scen] = {"gt": 0, "tp": 0, "recall": 0.0}
            by_scenario[scen]["gt"] += 1
            if gi in matched_set:
                by_scenario[scen]["tp"] += 1

        p_f = ev.tp / max(ev.pred_count, 1) if ev.pred_count else (1.0 if ev.gt_count == 0 else 0.0)
        r_f = ev.tp / max(ev.gt_count, 1) if ev.gt_count else 1.0
        per_frame.append({
            "frame_index": fidx,
            "gt": ev.gt_count,
            "pred": ev.pred_count,
            "tp": ev.tp,
            "missed": ev.missed,
            "fp": ev.fp,
            "duplicates": ev.duplicates,
            "precision": round(p_f, 4),
            "recall": round(r_f, 4),
        })

    precision = total_tp / max(total_pred, 1) if total_pred else 0.0
    recall = total_tp / max(total_gt, 1) if total_gt else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    for d in by_size.values():
        d["recall"] = round(d["tp"] / max(d["gt"], 1), 4) if d["gt"] else 0.0
    for d in by_scenario.values():
        d["recall"] = round(int(d["tp"]) / max(int(d["gt"]), 1), 4) if d["gt"] else 0.0

    return {
        "gt_count": total_gt,
        "pred_count": total_pred,
        "tp": total_tp,
        "missed": total_missed,
        "fp": total_fp,
        "duplicates": total_dups,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "by_size": by_size,
        "by_scenario": by_scenario,
        "per_frame": per_frame,
    }
