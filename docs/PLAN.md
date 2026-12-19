# Build plan

| Phase | Goal | Done when |
|---|---|---|
| 1 | Detect + track people, count per zone, density heatmap | Webcam/video shows boxes, IDs, zone counts; alert when zone > limit |
| 2 | Dashboard | Browser shows live counts, risk per zone, alert log; operator can confirm/dismiss |
| 3 | Abnormal behaviour | Speed, direction change, density rise, dwell time -> zone risk score (low/med/high) |
| 4 | Weapon detection | Custom YOLO (guns, knives) with hard negatives (phones, umbrellas); unattended bag via tracking |
| 5 | Public reporting | Web form + (optional) Telegram bot; DistilBERT category/urgency; cross-check with camera zone |
| 6 | Medical emergency | Fall/collapse via pose keypoints; nearest hospitals with distance and phone |
| 7 | Evaluate + report | Metrics (mAP, F1, false alarms/hour), demo video, final report |

## Datasets
Counting: UCF-QNRF, ShanghaiTech. Weapons: YouTube-GDD, Roboflow weapon sets plus own hard negatives. Anomaly: UCF-Crime, XD-Violence. Fire/smoke: Catargiu et al. dataset. Train on free Colab/Kaggle GPU; keep weights in models/.

## Phase 1 acceptance tests
- tests/test_zones.py and tests/test_risk.py pass
- `python -m app.main --demo` serves /api/state with zone counts
