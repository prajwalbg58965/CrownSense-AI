import argparse
import logging
import threading
import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from app.api.routes import router
from app.config import CONFIG
from app import pipeline

app = FastAPI(title="Crowd Sense")
app.include_router(router)
app.mount("/", StaticFiles(directory="dashboard", html=True), name="dashboard")

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--tiles", nargs="?", const="on", choices=["off", "on", "auto"], default=None)
    ap.add_argument("--backend", choices=["yolo", "tiled", "dmcount", "auto"], default=CONFIG.counting_backend)
    ap.add_argument("--no-loop", action="store_true")
    ap.add_argument("--offline", action="store_true", help="Process video offline into MP4 + JSON replay")
    ap.add_argument("--out", default=None, help="Output base path for --offline (e.g. data/replays/run1)")
    ap.add_argument("--port", type=int, default=CONFIG.port)
    a = ap.parse_args()
    tiling_arg = CONFIG.tiling if a.tiles is None else a.tiles
    loop_arg = False if a.no_loop else CONFIG.loop_video
    if a.offline:
        pipeline.run_offline(
            a.source,
            out=a.out,
            tiling=tiling_arg,
            counting_backend=a.backend,
        )
    else:
        threading.Thread(
            target=pipeline.run,
            args=(a.source, a.demo, a.show, tiling_arg, a.backend, loop_arg),
            daemon=True,
        ).start()
        uvicorn.run(app, host="0.0.0.0", port=a.port)
