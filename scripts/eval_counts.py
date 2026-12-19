"""Evaluate YOLO, Tiled YOLO, and DM-Count backends against manual frame counts."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys
import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import CONFIG
from app.core.counting import CountBackend, DMCountBackend, TiledYoloBackend, YoloBackend
from app.core.zones import ZoneMap, load_zones


def load_ground_truth(csv_path: str | Path) -> list[tuple[int, str, float]]:
    """Read (frame_index, zone, manual_count) rows from a CSV file."""
    rows: list[tuple[int, str, float]] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append((
                int(row["frame_index"]),
                str(row["zone"]).strip(),
                float(row["manual_count"]),
            ))
    return rows


def compute_mae(errors: list[float]) -> float | None:
    return (sum(errors) / len(errors)) if errors else None


def evaluate(
    video_path: str | Path,
    csv_path: str | Path,
    backends: dict[str, CountBackend],
    zone_map: ZoneMap,
) -> tuple[list[dict], dict[str, float | None]]:
    """Run all provided backends on the frames listed in csv_path and compute MAE."""
    rows = load_ground_truth(csv_path)
    by_frame: dict[int, list[tuple[str, float]]] = defaultdict(list)
    for frame_idx, zone, manual in rows:
        by_frame[frame_idx].append((zone, manual))

    if not by_frame:
        return [], {name: None for name in backends}

    max_frame = max(by_frame)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video: {video_path}")

    results: list[dict] = []
    abs_errors: dict[str, list[float]] = {name: [] for name in backends}
    try:
        frame_idx = 0
        while frame_idx <= max_frame:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx in by_frame:
                preds = {name: backend.count_zones(frame, zone_map) for name, backend in backends.items()}
                for zone, manual in by_frame[frame_idx]:
                    record: dict = {"frame_index": frame_idx, "zone": zone, "manual": manual}
                    for name, zone_counts in preds.items():
                        val = zone_counts.get(zone, 0.0)
                        record[name] = val
                        abs_errors[name].append(abs(val - manual))
                    results.append(record)
            frame_idx += 1
    finally:
        cap.release()

    maes = {name: compute_mae(errs) for name, errs in abs_errors.items()}
    return results, maes


def save_results_csv(
    out_path: str | Path,
    results: list[dict],
    maes: dict[str, float | None],
    names: list[str],
) -> None:
    """Write per-frame backend counts and MAE summary to a CSV file."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["frame_index", "zone", "manual_count", *names]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            out_row = {
                "frame_index": row["frame_index"],
                "zone": row["zone"],
                "manual_count": f"{row['manual']:.1f}",
            }
            for n in names:
                out_row[n] = f"{row[n]:.1f}" if n in row else ""
            writer.writerow(out_row)
        mae_row = {"frame_index": "MAE", "zone": "", "manual_count": ""}
        for n in names:
            val = maes.get(n)
            mae_row[n] = f"{val:.2f}" if val is not None else "N/A"
        writer.writerow(mae_row)


def print_report(results: list[dict], maes: dict[str, float | None], names: list[str]) -> None:
    headers = ["frame", "zone", "manual", *names]
    print(" | ".join(f"{h:>10}" for h in headers))
    print("-" * (13 * len(headers)))
    for row in results:
        vals = [
            f"{row['frame_index']:>10d}",
            f"{row['zone']:>10s}",
            f"{row['manual']:>10.1f}",
            *[f"{row[n]:>10.1f}" if n in row else f"{'N/A':>10}" for n in names],
        ]
        print(" | ".join(vals))
    print("\nMAE summary:")
    for name in names:
        mae = maes.get(name)
        print(f"  {name}: {mae:.2f}" if mae is not None else f"  {name}: N/A")


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare counting backends against manual CSV counts.")
    ap.add_argument("--video", required=True, help="Path to video file")
    ap.add_argument("--csv", required=True, help="CSV with frame_index,zone,manual_count columns")
    ap.add_argument("--model", default=CONFIG.model_path, help="YOLO weights path")
    ap.add_argument("--weights", default=CONFIG.dmcount_weights, help="DM-Count weights path")
    ap.add_argument("--out", default="docs/count_results.csv", help="Output CSV path")
    args = ap.parse_args()

    backends: dict[str, CountBackend] = {
        "yolo": YoloBackend(
            model_path=args.model,
            conf=CONFIG.conf,
            person_class=CONFIG.person_class,
            imgsz=CONFIG.imgsz,
            min_box_height=CONFIG.min_box_height,
            create_conf=CONFIG.track_create_conf,
            min_hits=CONFIG.track_min_hits,
            max_box_age_ms=CONFIG.max_box_age_ms,
        ),
        "tiled": TiledYoloBackend(
            model_path=args.model,
            conf=CONFIG.conf,
            person_class=CONFIG.person_class,
            imgsz=CONFIG.imgsz,
            tile_size=CONFIG.tile_size,
            tile_overlap=CONFIG.tile_overlap,
            tile_nms_iou=CONFIG.tile_nms_iou,
            tile_iomin_thresh=CONFIG.tile_iomin_thresh,
            tile_border_margin=CONFIG.tile_border_margin,
            min_box_height=CONFIG.min_box_height,
            auto_median_height=CONFIG.tile_auto_median_height,
            create_conf=CONFIG.track_create_conf,
            min_hits=CONFIG.track_min_hits,
            max_box_age_ms=CONFIG.max_box_age_ms,
        ),
    }
    wpath = Path(args.weights)
    if wpath.is_file():
        backends["dmcount"] = DMCountBackend(
            weights_path=wpath,
            every_n_frames=1,
            tile_size=CONFIG.dmcount_tile_size,
            tile_overlap=CONFIG.dmcount_tile_overlap,
            create_conf=CONFIG.track_create_conf,
            min_hits=CONFIG.track_min_hits,
            max_box_age_ms=CONFIG.max_box_age_ms,
        )
    else:
        print(f"[warn] DM-Count weights not found at {wpath}; skipping dmcount backend.")

    zone_specs = load_zones(CONFIG.zones_path, CONFIG.zones, CONFIG.zone_limit)
    zmap = ZoneMap(zone_specs, default_limit=CONFIG.zone_limit)
    results, maes = evaluate(args.video, args.csv, backends, zmap)
    names = list(backends.keys())
    print_report(results, maes, names)
    save_results_csv(args.out, results, maes, names)
    print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
