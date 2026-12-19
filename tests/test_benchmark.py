import json
from pathlib import Path
from app.core.benchmark import compute_detection_metrics, evaluate_frame_detections


def test_evaluate_frame_detections_tp_fp_missed_duplicates():
    gt = [
        [10, 10, 30, 50],   # small (h=40)
        [100, 20, 140, 140],  # large (h=120)
        [200, 20, 230, 90],   # missed (h=70, medium)
    ]
    pred = [
        [10, 10, 30, 50],     # matches GT 0
        [101, 21, 140, 139],  # matches GT 1
        [102, 22, 138, 136],  # duplicate on GT 1!
        [500, 500, 520, 540],  # unmatched FP
    ]
    ev = evaluate_frame_detections(pred, gt, iou_thresh=0.45)
    assert ev.tp == 2
    assert ev.missed == 1
    assert ev.fp == 2
    assert ev.duplicates == 1

    agg = compute_detection_metrics([
        {
            "frame_index": 0,
            "pred_boxes": pred,
            "gt_boxes": gt,
            "gt_scenarios": ["crowded_background", "foreground", "escalator_traffic"],
        }
    ])
    assert agg["tp"] == 2
    assert agg["missed"] == 1
    assert agg["duplicates"] == 1
    assert agg["by_size"]["small"]["tp"] == 1
    assert agg["by_size"]["large"]["tp"] == 1
    assert agg["by_size"]["medium"]["tp"] == 0
    assert agg["by_scenario"]["crowded_background"]["recall"] == 1.0
    assert agg["by_scenario"]["escalator_traffic"]["recall"] == 0.0


def test_mall_gt_dataset_covers_all_six_scenarios():
    gt_file = Path("data/benchmarks/mall_gt.json")
    assert gt_file.is_file()
    data = json.loads(gt_file.read_text(encoding="utf-8"))
    assert len(data["frames"]) == 6
    scenarios = {
        ann["scenario"]
        for frame in data["frames"]
        for ann in frame["annotations"]
    }
    for required in (
        "crowded_background",
        "escalator_traffic",
        "central_gathering",
        "close_walkers",
        "partially_occluded",
        "foreground",
    ):
        assert required in scenarios
