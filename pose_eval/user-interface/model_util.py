from __future__ import annotations
 
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
import threading

_stop = threading.Event()
_current = None

# pose_eval/
ROOT = Path(__file__).resolve().parent.parent
print(ROOT)
GVHMR = ROOT / "GVHMR"
VIDEOS = ROOT / "videos"
RESULTS = ROOT / "results"

# Interpreter of the `gvhmr` env. Defaults to the one running the UI; override if the UI lives elsewhere.
PYTHON = os.environ.get("PIPELINE_PYTHON", sys.executable)
 
CKPT_REL = Path("ret_distilbert_dataPSA2ftPSH2/seed1/checkpoint_best.pth")
CKPT_DIRS = [ROOT / "checkpoints", ROOT.parent.parent / "pose_eval" / "checkpoints"]
 
def find_checkpoint() -> Path | None:
    for d in CKPT_DIRS:
        if (d / CKPT_REL).is_file():
            return d / CKPT_REL
    return None
 
def preflight() -> list[str]:
    problems = []
    if shutil.which("ffmpeg") is None:
        problems.append("ffmpeg is not on PATH")
    if shutil.which("ffprobe") is None:
        problems.append("ffprobe is not on PATH (Gradio needs it to show the result video)")
    if not (GVHMR / "tools" / "demo" / "demo.py").is_file():
        problems.append("GVHMR/ is missing")
    if not (ROOT / "evaluate_poses_GVHMR.py").is_file():
        problems.append("evaluate_poses_GVHMR.py is not in this folder")
    if find_checkpoint() is None:
        problems.append(f"PoseScript checkpoint not found (checkpoints/{CKPT_REL})")
    for rel in ("body_models/smpl/SMPL_NEUTRAL.pkl", "body_models/smplx/SMPLX_NEUTRAL.npz"):
        if not (GVHMR / "inputs" / "checkpoints" / rel).is_file():
            problems.append(f"licensed model file missing: GVHMR/inputs/checkpoints/{rel}")
    return problems
 
def new_run_name() -> str:
    # Letters, numbers, underscores only; unique so GVHMR never reuses stale predictions.
    return time.strftime("ui_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:4]

def _stream(cmd, cwd, log_file, env=None):
    full_env = {**os.environ, "PYTHONUNBUFFERED": "1", **(env or {})}
    with open(log_file, "a") as log:
        if _stop.is_set(): raise RuntimeError("Cancelled")
        proc = subprocess.Popen(cmd, cwd=cwd, env=full_env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        global _current; _current = proc
        if _stop.is_set(): raise RuntimeError("Cancelled")
    try:
        rc = proc.wait()
    finally:
        # we were cancelled mid-run
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
            proc.wait()
    if rc != 0:
        tail = "\n".join(Path(log_file).read_text(errors="replace").splitlines()[-15:])
        raise RuntimeError(f"{Path(cmd[0]).name} failed (exit {rc}). Last output:\n{tail}")

def cancel():
    _stop.set()
    if _current and _current.poll() is None:
        try:
            os.killpg(os.getpgid(_current.pid), signal.SIGTERM)
        except ProcessLookupError:
            pass

def run_job(teacher: str, student: str, stationary: bool = True, offset: int = 0) -> object:
    if os.environ.get("UI_DEMO"):
        d = RESULTS / "test"      # copy summary.json, frame_scores.csv and any short mp4 named comparison.mp4 here
        time.sleep(2)
        return {"run": "test", "dir": d, "video": d / "comparison.mp4",
                "summary": json.loads((d / "summary.json").read_text()),
                "frame_scores": d / "frame_scores.csv"}

    _stop.clear()

    problems = preflight()
    if problems:
        raise RuntimeError("Setup incomplete:\n- " + "\n- ".join(problems))
 
    run = new_run_name()
    vid_dir, res_dir = VIDEOS / run, RESULTS / run
    vid_dir.mkdir(parents=True)
    gvhmr_env = {"PYTHONPATH": os.pathsep.join(filter(None, [str(GVHMR), os.environ.get("PYTHONPATH")]))}

    log_file = vid_dir / "pipeline.log"
    log_file.mkdir(parents=True)

    # Use ffmpeg to convert videos to 30 fps and match their encodings
    for who, src in (("teacher", teacher), ("student", student)):
        _stream(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "warning", "-n", "-i", src,
             "-an", "-vf", "fps=30", "-c:v", "libx264", "-pix_fmt", "yuv420p",
             str(vid_dir / f"{who}.mp4")], ROOT, log_file)

    # 
    for n, who in enumerate(("teacher", "student"), start=2):
        cmd = [PYTHON, "tools/demo/demo.py", "--video", f"../videos/{run}/{who}.mp4",
               "--output_root", f"outputs/{run}"]
        if stationary:
            cmd.append("-s")
        _stream(cmd, GVHMR, log_file, gvhmr_env)
        if not (GVHMR / "outputs" / run / who / "hmr4d_results.pt").is_file():
            raise RuntimeError(f"GVHMR finished but produced no hmr4d_results.pt for the {who} video")
 
    base = f"GVHMR/outputs/{run}"
    cmd = [PYTHON, "evaluate_poses_GVHMR.py", "--assets-root", ".",
           "--teacher", f"{base}/teacher/hmr4d_results.pt",
           "--student", f"{base}/student/hmr4d_results.pt",
           "--teacher-video", f"{base}/teacher/0_input_video.mp4",
           "--student-video", f"{base}/student/0_input_video.mp4",
           "--checkpoint", str(find_checkpoint()),
           "--output", f"results/{run}"]
    if offset:
        cmd += ["--offset", str(offset)]
    _stream(cmd, ROOT, log_file)
 
    video = res_dir / "comparison.mp4"
    if not video.is_file():
        raise RuntimeError("The comparison finished but results/<run>/comparison.mp4 was not created")
    summary_file = res_dir / "summary.json"
    
    return {
        "run": run,
        "dir": res_dir,
        "video": video,
        "summary": json.loads(summary_file.read_text()) if summary_file.is_file() else {},
        "frame_scores": res_dir / "frame_scores.csv",
    }
 