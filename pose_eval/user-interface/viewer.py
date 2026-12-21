"""Serve the comparison window and keep its CUDA renderer in the GauHuman environment."""
import atexit
import json
import secrets
import subprocess
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import HTMLResponse

HERE = Path(__file__).resolve().parent
GAU = HERE.parents[1] / "gauhuman"
PYTHON = GAU / "gauhuman-venv/bin/python"
app = FastAPI()
views = {}
lock = threading.Lock()
worker = None


# Browser requests can only select comparisons registered by the grader.
def window(folder, scores):
    token = secrets.token_hex(16)
    views[token] = folder, scores["total"].round(2).tolist()
    return (f'<iframe title="Interactive teacher and student" src="/dance/{token}" '
            'style="display:block;width:100%;height:clamp(420px,60vw,690px);border:0;border-radius:16px" '
            'allowfullscreen></iframe>')


def comparison(token):
    if token not in views:
        raise HTTPException(404, "Reload the experiment to reopen this comparison")
    return views[token]


@app.get("/dance/{token}")
def page(token):
    folder, scores = comparison(token)
    # The extension has its own matched indices and shares the original RGB and avatars.
    if folder.name == "choreography":
        folder = folder.parent
    # Presets can have two independently trained pairs for the same set of recordings.
    training = {}
    if (folder.parent / "avatars.json").is_file():
        label = "FlowHMR" if (folder.parent / "flow_motion").is_dir() else "GVHMR"
        training["original"] = label
    if (folder.parent / "avatars_flowhmr.json").is_file():
        training["flowhmr"] = "FlowHMR"
    settings = dict(scores=scores, training=training,
                    pixels=all((folder / f"{role}_rgb.mp4").is_file() for role in ("teacher", "student")),
                    method="FlowHMR" if folder.name == "flowhmr" else "GVHMR")
    html = (HERE / "viewer.html").read_text().replace("/*SETTINGS*/", json.dumps(settings))
    return HTMLResponse(html)


@atexit.register
def close():
    if worker and worker.poll() is None:
        worker.terminate()


# One renderer shares trained avatars across models. Serialize access to its frame stream.
@app.get("/dance/{token}/frame")
def frame(token: str, index: int, yaw: float, pitch: float, zoom: float, x: float, y: float,
          mode: str, errors: bool, training: str = "original"):
    global worker
    folder, scores = comparison(token)
    if not (0 <= index < len(scores) and mode in ("mesh", "avatar", "pixels")
            and training in ("original", "flowhmr") and -80 <= pitch <= 80
            and 0.4 <= zoom <= 5 and abs(x) <= 4 and abs(y) <= 4 and abs(yaw) <= 360):
        raise HTTPException(400, "Invalid frame or camera")
    args = [str(folder.resolve()), index, yaw, pitch, zoom, x, y, mode, errors, training]
    with lock:
        if worker is None or worker.poll() is not None:
            worker = subprocess.Popen([PYTHON, GAU / "live_scene.py"], cwd=GAU / "GauHuman",
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        worker.stdin.write((json.dumps(args) + "\n").encode())
        worker.stdin.flush()
        length = int.from_bytes(worker.stdout.read(4), "big")
        data = worker.stdout.read(length)
    if not data or len(data) != length:
        raise HTTPException(500, "Renderer failed. Check the UI terminal.")
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})
