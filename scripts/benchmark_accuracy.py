"""Manual ground-truth annotation & accuracy benchmark for CrowdSense detection.

Usage:
  # Create / refine manual annotations interactively with OpenCV ROI selection:
  python -m scripts.benchmark_accuracy --annotate --video data/videos/12876-242487530_medium.mp4 --frames 0,60,120,180,240,300 --out data/benchmarks/mall_gt.json

  # Benchmark Baseline vs Improved pipeline (and optional --sweep):
  python -m scripts.benchmark_accuracy --gt data/benchmarks/mall_gt.json
  python -m scripts.benchmark_accuracy --gt data/benchmarks/mall_gt.json --sweep
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np

from app.config import Config
from app.core.benchmark import box_iou_matrix, compute_detection_metrics, infer_scenario_tag
from app.core.detector import PersonTracker
from app.core.gpu import get_gpu_stats, resolve_device


def annotate_video_frames(video_path: str, frame_indices: list[int], out_path: Path) -> None:
    """Interactive OpenCV ROI annotator for ground-truth person bounding boxes."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    existing: dict[int, list[dict]] = {}
    if out_path.exists():
        raw = json.loads(out_path.read_text(encoding="utf-8"))
        for f in raw.get("frames", []):
            existing[int(f["frame_index"])] = list(f.get("annotations", []))

    frames_out: list[dict] = []
    for fidx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok:
            print(f"Skipping unreadable frame {fidx}")
            continue
        h, w = frame.shape[:2]
        preview = frame.copy()
        for idx, ann in enumerate(existing.get(fidx, [])):
            x1, y1, x2, y2 = [int(round(v)) for v in ann["box"]]
            cv2.rectangle(preview, (x1, y1), (x2, y2), (0, 210, 0), 1)
            cv2.putText(preview, str(idx), (x1, max(12, y1 - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 210, 0), 1)

        win = f"Annotate Frame {fidx} (drag box + SPACE/ENTER to add, ESC when done)"
        rois = cv2.selectROIs(win, preview, showCrosshair=True, fromCenter=False)
        cv2.destroyWindow(win)

        boxes: list[list[float]] = []
        if existing.get(fidx) and len(rois) == 0:
            boxes = [list(a["box"]) for a in existing[fidx]]
        else:
            for rx, ry, rw, rh in rois:
                if rw >= 6 and rh >= 10:
                    boxes.append([float(rx), float(ry), float(rx + rw), float(ry + rh)])

        arr = np.asarray(boxes, dtype=np.float32).reshape(-1, 4) if boxes else np.empty((0, 4), dtype=np.float32)
        iou = box_iou_matrix(arr, arr)
        if len(arr):
            np.fill_diagonal(iou, 0.0)
        overlaps = (iou >= 0.05).sum(axis=1) if len(arr) else []

        anns = []
        for i, box in enumerate(boxes):
            anns.append({
                "id": i,
                "box": [round(float(v), 1) for v in box],
                "scenario": infer_scenario_tag(box, w, h, int(overlaps[i])),
            })
        frames_out.append({"frame_index": int(fidx), "width": w, "height": h, "annotations": anns})
        print(f"Frame {fidx}: recorded {len(anns)} ground-truth people")

    cap.release()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"video": video_path, "frames": frames_out}
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved ground-truth dataset to {out_path}")


def _load_gt_frames(gt_path: Path) -> tuple[str, list[dict]]:
    data = json.loads(gt_path.read_text(encoding="utf-8"))
    video_path = str(data["video"])
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open GT video: {video_path}")

    loaded: list[dict] = []
    for entry in data["frames"]:
        fidx = int(entry["frame_index"])
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Could not read frame {fidx} from {video_path}")
        gt_boxes = [list(a["box"]) for a in entry.get("annotations", [])]
        gt_scenarios = [str(a.get("scenario", "")) for a in entry.get("annotations", [])]
        loaded.append({
            "frame_index": fidx,
            "frame": frame,
            "gt_boxes": gt_boxes,
            "gt_scenarios": gt_scenarios,
        })
    cap.release()
    return video_path, loaded


def _run_config_on_gt(
    label: str,
    gt_frames: list[dict],
    tracker_kwargs: dict,
    *,
    create_conf: float,
    detect_fn_mode: str = "filtered",
    input_max_width: int = 0,
    iou_thresh: float = 0.45,
) -> dict:
    """Evaluate a single detector configuration over loaded GT frames."""
    tracker = PersonTracker(**tracker_kwargs)
    eval_items: list[dict] = []
    latencies_ms: list[float] = []

    # Warmup pass
    if gt_frames:
        f0 = gt_frames[0]["frame"]
        if input_max_width and f0.shape[1] > input_max_width:
            h, w = f0.shape[:2]
            nh = round(h * input_max_width / w)
            f0 = cv2.resize(f0, (input_max_width, nh))
        tracker(f0)
        tracker.reset()

    for item in gt_frames:
        raw = item["frame"]
        orig_h, orig_w = raw.shape[:2]
        src = raw
        if input_max_width and orig_w > input_max_width:
            nh = round(orig_h * input_max_width / orig_w)
            src = cv2.resize(raw, (input_max_width, nh), interpolation=cv2.INTER_AREA)

        t0 = time.perf_counter()
        tracker.reset()  # Per-frame static GT evaluation: inspect detector output cleanly
        tracks = tracker(src)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        if detect_fn_mode == "raw":
            boxes = tracker.last_diagnostics.get("raw_boxes", [])
            scores = tracker.last_diagnostics.get("raw_scores", [])
        else:
            # Filter by create_conf (mimicking first-frame track admission threshold)
            boxes = [list(t.box) for t in tracks if t.conf >= create_conf]
            scores = [float(t.conf) for t in tracks if t.conf >= create_conf]

        if src.shape[:2] != raw.shape[:2] and boxes:
            sx = orig_w / src.shape[1]
            sy = orig_h / src.shape[0]
            boxes = [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in boxes]

        eval_items.append({
            "frame_index": item["frame_index"],
            "pred_boxes": boxes,
            "pred_scores": scores,
            "gt_boxes": item["gt_boxes"],
            "gt_scenarios": item["gt_scenarios"],
        })

    metrics = compute_detection_metrics(eval_items, iou_thresh=iou_thresh)
    avg_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    gpu = get_gpu_stats(resolve_device("auto"))
    return {
        "label": label,
        "avg_ms": round(avg_ms, 2),
        "fps": round(1000.0 / avg_ms, 1) if avg_ms > 0 else 0.0,
        "gpu_util": gpu["gpu_util_pct"],
        "vram_mb": gpu["vram_used_mb"],
        **metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="CrowdSense Person Detection Benchmark")
    parser.add_argument("--annotate", action="store_true", help="Run interactive GT annotation")
    parser.add_argument("--video", default="data/videos/12876-242487530_medium.mp4")
    parser.add_argument("--frames", default="0,60,120,180,240,300")
    parser.add_argument("--out", default="data/benchmarks/mall_gt.json")
    parser.add_argument("--gt", default="data/benchmarks/mall_gt.json")
    parser.add_argument("--sweep", action="store_true", help="Also run resolution/confidence/NMS sweep")
    parser.add_argument("--iou", type=float, default=0.45, help="GT matching IoU threshold")
    parser.add_argument("--save-json", default="", help="Optional path to save benchmark summary JSON")
    args = parser.parse_args()

    if args.annotate:
        fidxs = [int(x.strip()) for x in args.frames.split(",") if x.strip()]
        annotate_video_frames(args.video, fidxs, Path(args.out))
        return

    gt_path = Path(args.gt)
    if not gt_path.exists():
        raise SystemExit(f"Ground truth file not found: {gt_path}. Run with --annotate first.")

    video_path, gt_frames = _load_gt_frames(gt_path)
    print(f"Benchmarking against GT: {gt_path} ({len(gt_frames)} frames from {video_path})")

    cfg = Config()
    runs: list[tuple[str, dict, float, int]] = [
        (
            "Original Baseline (yolov8n @640, proc960, conf=0.20, create=0.35, min_h=20)",
            dict(
                model_path="yolov8n.pt",
                conf=0.20,
                imgsz=640,
                tiling="off",
                min_box_height=20,
                create_conf=0.35,
                device=cfg.device,
            ),
            0.35,
            960,
        ),
    ]
    if hasattr(cfg, "nms_iou"):
        runs.append((
            "Improved Full-Frame Cycle (yolov8m @1280, conf=0.16, create=0.18, half)",
            dict(
                model_path=cfg.model_path,
                conf=cfg.conf,
                imgsz=cfg.imgsz,
                iou=cfg.nms_iou,
                use_half=cfg.use_half,
                tiling="off",
                min_box_height=cfg.min_box_height,
                min_box_width=cfg.min_box_width,
                max_box_aspect_ratio=cfg.max_box_aspect_ratio,
                create_conf=cfg.track_create_conf,
                track_buffer=cfg.track_buffer,
                track_match_thresh=cfg.track_match_thresh,
                device=cfg.device,
            ),
            cfg.track_create_conf,
            cfg.processing_width,
        ))
        runs.append((
            "Improved Config w/ Batched SAHI (yolov8m 1280 + 6x640@25%, conf=0.16, create=0.18, half)",
            dict(
                model_path=cfg.model_path,
                conf=cfg.conf,
                imgsz=cfg.imgsz,
                iou=cfg.nms_iou,
                use_half=cfg.use_half,
                tiling=cfg.tiling,
                tile_size=cfg.tile_size,
                tile_overlap=cfg.tile_overlap,
                tile_nms_iou=cfg.tile_nms_iou,
                tile_iomin_thresh=cfg.tile_iomin_thresh,
                tile_border_margin=cfg.tile_border_margin,
                sahi_interval=cfg.sahi_interval,
                min_box_height=cfg.min_box_height,
                min_box_width=cfg.min_box_width,
                max_box_aspect_ratio=cfg.max_box_aspect_ratio,
                auto_median_height=cfg.tile_auto_median_height,
                create_conf=cfg.track_create_conf,
                track_buffer=cfg.track_buffer,
                track_match_thresh=cfg.track_match_thresh,
                device=cfg.device,
            ),
            cfg.track_create_conf,
            cfg.processing_width,
        ))

    if args.sweep:
        import inspect
        pt_params = inspect.signature(PersonTracker.__init__).parameters
        for weights in ("yolov8n.pt", "yolov8m.pt"):
            for imgsz in (640, 960, 1280):
                for conf in (0.15, 0.20, 0.25, 0.30):
                    kw = dict(
                        model_path=weights,
                        conf=conf,
                        imgsz=imgsz,
                        tiling="off",
                        min_box_height=14,
                        create_conf=conf,
                        device=cfg.device,
                    )
                    if "iou" in pt_params:
                        kw["iou"] = 0.55
                    runs.append((f"Sweep {weights} imgsz={imgsz} conf={conf:.2f} full-frame", kw, conf, 0))
            kw_sahi = dict(
                model_path=weights,
                conf=0.18,
                imgsz=1280,
                tiling="on",
                tile_size=640,
                tile_overlap=0.25,
                tile_nms_iou=0.50,
                tile_iomin_thresh=0.70,
                min_box_height=14,
                create_conf=0.18,
                device=cfg.device,
            )
            if "iou" in pt_params:
                kw_sahi["iou"] = 0.55
            runs.append((f"Sweep {weights} SAHI(1280+640@25%) conf=0.18", kw_sahi, 0.18, 0))

    results: list[dict] = []
    for label, kwargs, create_conf, max_w in runs:
        res = _run_config_on_gt(label, gt_frames, kwargs, create_conf=create_conf, input_max_width=max_w, iou_thresh=args.iou)
        results.append(res)
        s = res["by_size"]
        print(
            f"\n[{res['label']}]\n"
            f"  GT={res['gt_count']}  Pred={res['pred_count']}  TP={res['tp']}  Missed={res['missed']}  "
            f"FP={res['fp']}  Dups={res['duplicates']}\n"
            f"  Precision={res['precision']*100:.1f}%  Recall={res['recall']*100:.1f}%  F1={res['f1']*100:.1f}%  "
            f"Latency={res['avg_ms']:.1f}ms ({res['fps']} FPS)  VRAM={res['vram_mb']}MB\n"
            f"  Size Recall -> Small(<50px): {s['small']['tp']}/{s['small']['gt']} ({s['small']['recall']*100:.1f}%) | "
            f"Medium(50-110px): {s['medium']['tp']}/{s['medium']['gt']} ({s['medium']['recall']*100:.1f}%) | "
            f"Large(>=110px): {s['large']['tp']}/{s['large']['gt']} ({s['large']['recall']*100:.1f}%)"
        )
        sc_parts = [f"{k}={v['tp']}/{v['gt']}({v['recall']*100:.0f}%)" for k, v in sorted(res["by_scenario"].items())]
        print("  Scenarios  ->", ", ".join(sc_parts))

    if args.save_json:
        Path(args.save_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"\nSaved full benchmark results to {args.save_json}")


if __name__ == "__main__":
    main()
