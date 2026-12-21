"""Run the grader and group tracker from the local Gradio app."""
import json
import os
import zipfile
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
RUNS = RESULTS / "runs"
SELECT = ROOT.parent / "select_dancers/select_dancer.py"
PYTHON = os.environ.get("PIPELINE_PYTHON", sys.executable)

# Map each experiment name to its folder in results/library.
PRESETS = {
    "Stationary · Accurate": RESULTS / "library/stationary_accurate",
    "Stationary · Wrong angles": RESULTS / "library/stationary_wrong_angles",
    "Stationary · Inaccurate": RESULTS / "library/stationary_inaccurate",
    "Teacher and student · Take 1": RESULTS / "library/first_pair",
    "Group selection · Side-by-side test clip": RESULTS / "library/group_test",
}

# Keep the process for each browser session separate so Stop only cancels that user's job.
active = {}


def new_run(prefix):
    RUNS.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=RUNS)).resolve()


def cancel(session):
    process = active.get(session)
    if process and process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass


# Run each stage with its own process group so Stop also reaches the model subprocesses.
def execute(session, folder, *command):
    env = os.environ.copy()
    paths = [str(ROOT / "GVHMR")]
    if SELECT in command:
        paths.append(str(ROOT / ".ui-sam"))
        env["HF_HUB_CACHE"] = str((ROOT / ".ui-hub").resolve())
    env["PYTHONPATH"] = os.pathsep.join(paths)
    log = folder / "run.log"
    with log.open("a") as stream:
        process = subprocess.Popen(list(map(str, command)), cwd=ROOT, env=env, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        active[session] = process
        try:
            status = process.wait()
        finally:
            active.pop(session, None)
    if status < 0:
        raise ValueError("Run stopped.")
    if status:
        message = log.read_text(errors="replace").strip().splitlines()
        raise ValueError(f"{message[-1] if message else 'Run failed'}\nSee {log}")


# Store each comparison separately, even when the teacher or student is reused.
def run_job(session, teacher, student, model, stationary, offset, redo):
    if not teacher or not student:
        raise ValueError("Add a teacher and a student video.")
    if not stationary and model != "gvhmr":
        raise ValueError("Select GVHMR for a moving camera.")
    folder = new_run("pair_")
    flags = []
    if redo:
        flags.append("--redo-teacher")
    if not stationary:
        flags.append("--moving-camera")
    execute(session, folder, PYTHON, "run_pipeline.py", "--teacher", teacher, "--student", student,
            "--model", model, "--offset", int(offset or 0), "--output", folder, "--save-motion", *flags)
    return folder


# Match the 30 fps timeline used by GVHMR before assigning any dancer IDs.
def find_dancers(session, video, segment):
    if not video:
        raise ValueError("Add a group video first.")
    folder = new_run("group_")
    clip = folder / "group.mp4"
    execute(session, folder, "ffmpeg", "-loglevel", "error", "-i", video, "-an", "-vf", "fps=30",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", clip)
    flags = [] if segment else ["--no-sam"]
    execute(session, folder, PYTHON, SELECT, "find", clip, *flags)
    tracks = np.load(folder / "group_people/tracks.npy", allow_pickle=False)
    ids = sorted(set(tracks[:, 1].astype(int).tolist()))
    if len(ids) < 2:
        raise ValueError("Fewer than two dancers were detected. Try a wider shot.")
    return folder, [str(i) for i in ids]


# Reuse the numbered tracks for another pair without overwriting the first comparison.
def grade_group(session, folder, teacher, student, stationary):
    if not folder or not teacher or not student:
        raise ValueError("Find the dancers and select both roles first.")
    if set(teacher) & set(student):
        raise ValueError("Choose different dancers for the teacher and student.")
    run = new_run("selection_")
    motion = run / "motion"
    flags = [] if stationary else ["--moving-camera"]
    execute(session, run, PYTHON, SELECT, "pick", folder / "group.mp4", "--output", motion,
            "--teacher", ",".join(teacher), "--student", ",".join(student), *flags)
    execute(session, run, PYTHON, "run_pipeline.py", "--selected", motion, "--model", "gvhmr",
            "--output", run)
    return run


# Recompute after either the baseline data or the extension changes.
def add_choreography(session, folder):
    script = ROOT / "grade_choreography.py"
    inputs = [script, folder / "details.npz", folder / "summary.json",
              folder / "teacher_smplx.npz", folder / "student_smplx.npz"]
    latest = max(p.stat().st_mtime_ns for p in inputs)
    outputs = [folder / "choreography" / name for name in ("summary.json", "frame_scores.csv", "details.npz")]
    if not all(p.is_file() and p.stat().st_mtime_ns >= latest for p in outputs):
        execute(session, new_run("grading_"), PYTHON, script, folder)


# Read the same files for a saved experiment and a newly graded pair.
def read_result(folder):
    summary = json.loads((folder / "summary.json").read_text())
    scores = pd.read_csv(folder / "frame_scores.csv", usecols=["teacher_frame", "total"])
    if len(scores) != summary["matched_frames"]:
        raise ValueError(f"Incomplete comparison in {folder}")
    mode = "Choreography" if folder.name == "choreography" else "Baseline"
    return f"**{mode} · {summary['total']:.2f} / 100** · {len(scores)} frames", scores


# Only package the model's results. Raw motion and the other uploads stay outside the zip.
def download(folder):
    if not folder:
        raise ValueError("Choose a result first.")
    dest = new_run("download_") / folder.name
    # The baseline MP4 contains the original scores. Keep it out of the extension export.
    target = dest.with_suffix(".zip")
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(folder.iterdir()):
            if path.is_file():
                archive.write(path, path.name)
    return str(target)
