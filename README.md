# Crowd Sense

Real-time crowd monitoring, abnormal behaviour prediction, weapon detection, public reporting and medical emergency response.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m app.main --source 0            # webcam, or a path to a video in data/videos/
# open http://localhost:8000 (the web dashboard is the primary view)
```

### CLI flags
- `--source <0|path>`: Camera index or video path (default `0`).
- `--demo`: Synthetic crowd feed for testing without a camera or GPU.
- `--tiles [off|on|auto]`: Tiling mode (`--tiles` sets `on`, `auto` skips tiling when median full-frame person height exceeds `tile_auto_median_height`).
- `--backend {yolo,tiled,dmcount,auto}`: Counting backend (default `yolo`).
- `--port <port>`: Web server port (default `8000`).
- `--show`: Optional local OpenCV window (off by default; the browser console is the primary operator view).

## Zone file format (`data/zones.json`)
Zones are loaded from `data/zones.json` at startup (overriding the fallback `CONFIG.zones` in `app/config.py`) and can be edited live from the dashboard (**Edit zones**) or via `GET/POST /api/zones` and `DELETE /api/zones/{name}`:

```json
[
  {
    "name": "A",
    "polygon": [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]],
    "limit": 15
  }
]
```

- `name`: Unique non-empty zone identifier.
- `polygon`: List of at least 3 `[x, y]` vertices in normalized `0..1` coordinates.
- `limit`: Maximum safe crowd count for that zone (`>= 1`).

## Configuration (`app/config.py`)
Key fields in `Config`:
- **Detector & tiling**: `model_path` (`"yolov8m.pt"`), `imgsz` (`1280`), `conf` (`0.2`), `tiling` (`"off" | "on" | "auto"`), `tile_size` (`960`), `tile_overlap` (`0.2`), `tile_nms_iou` (`0.45`), `tile_iomin_thresh` (`0.7`), `tile_border_margin` (`2.0`), `min_box_height` (`20`), `tile_auto_median_height` (`120.0`).
- **Counting**: `counting_backend` (`"yolo" | "tiled" | "dmcount" | "auto"`), `dmcount_weights` (`"models/dmcount_qnrf.pth"`), `density_every_n` (`10`), `auto_density_threshold` (`20.0`), `dmcount_tile_size` (`640`), `dmcount_tile_overlap` (`0.2`).
- **Zones, density & heatmap**: `zones_path` (`"data/zones.json"`), `zone_limit` (`15`), `density_high_per_1k` (`0.15`), `heatmap_decay` (`0.92`), `heatmap_blur_ksize` (`41`), `heatmap_alpha` (`0.45`), `heatmap_radius` (`10`).
- **Optical flow & behaviour**: `flow_width` (`480`), `flow_every_n` (`3`), `flow_mag_thresh` (`1.2`), `flow_high_mag` (`4.0`), `flow_chaos_mag` (`1.0`), `behaviour_min_age_frames` (`30`), `behaviour_dwell_disp_px` (`25.0`), `behaviour_turn_angle_rad` (`1.570796`), `speed_run_thresh` (`150.0`).
- **Risk & alerts**: `risk_w_*` weights, `risk_med_thresh` (`0.5`), `risk_high_thresh` (`0.8`), `overcrowding_hold_s` (`3.0`), `alert_cooldown_s` (`30.0`), `alert_thumb_width` (`320`).
- **Server & stream**: `stream_jpeg_quality` (`80`), `stream_fps` (`15.0`), `port` (`8000`).

## Evaluating counting backends
Prepare a ground-truth CSV with columns `frame_index,zone,manual_count`, then run:

```bash
python scripts/eval_counts.py --video data/videos/sample.mp4 --csv data/ground_truth.csv
```

Optional flags: `--model <yolo_weights>`, `--weights <dmcount_weights>`, `--out docs/count_results.csv`. The script prints a side-by-side table and MAE per backend (`yolo`, `tiled`, `dmcount` when weights exist) and writes the result to `docs/count_results.csv`.

See `docs/PLAN.md` for the phased build plan.
