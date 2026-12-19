# Crowd Sense: agent instructions

Decision-support system for crowd safety (BCI586 mini project). A human operator verifies every alert; the system never acts on its own.

## Stack
Python 3.10+, Ultralytics YOLO (detection + ByteTrack tracking), OpenCV, FastAPI, plain HTML/JS dashboard (Leaflet map, Chart.js).

## Layout
- app/core/: pure logic, no web code (detector, tracker, zones, risk, weapons, falls, reports, hospitals)
- app/api/: FastAPI routes + websocket; imports from core only
- app/pipeline.py: video loop wiring core modules together
- dashboard/: static front end served by FastAPI
- tests/: pytest; core modules must be testable without a GPU or video

## Rules
- Clean multi-file structure; one responsibility per module; type hints; small functions.
- Config lives in app/config.py, never hard-coded in modules.
- Every alert is an `Alert` dataclass (app/core/models.py) with status `pending` until an operator confirms it.
- Run `pytest` and `python -m app.main --demo` before declaring a task done.
- Build in the order given in docs/PLAN.md; finish each phase before the next.
