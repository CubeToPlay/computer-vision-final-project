"""Recover and grade a pair of single-dancer videos using GVHMR or FlowHMR."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHECKPOINT = Path("ret_distilbert_dataPSA2ftPSH2/seed1/checkpoint_best.pth")
MODELS = ("gvhmr", "flowhmr")


def execute(*cmd, cwd=ROOT):
    env = os.environ.copy()
    env["PYTHONPATH"] = str(cwd) + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("OMP_NUM_THREADS", "4")
    env["OPENBLAS_NUM_THREADS"] = "1"
    subprocess.run(list(map(str, cmd)), cwd=cwd, env=env, check=True)


def clip_id(path):
    # Use file content so replacing a recording under the same name invalidates the cache.
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def inputs(folder, role, model):
    job = folder / role
    if model == "gvhmr":
        return job / "hmr4d_results.pt", job / "0_input_video.mp4"
    return folder / "converted.pt", job / f"{role}_30fps.mp4"


def recover(args, model, role, path):
    camera = "moving" if args.moving_camera else "static"
    folder = args.cache / model / f"{role}-{clip_id(path)}-{camera}"
    motion, video = inputs(folder, role, model)
    force = role == "teacher" and args.redo_teacher
    required = [motion, video]
    if model == "gvhmr" and args.save_motion:
        required.append(folder / role / "preprocess/bbx.pt")
    if model == "flowhmr":
        required += [folder / role / "flowhmr_latest.npz", folder / "keypoints.npy"]
    if model == "flowhmr" and args.save_motion:
        required.append(folder / role / f"{role}_bbox.npz")
    if not force and all(f.is_file() and f.stat().st_size for f in required):
        print(f"Reusing {model} {role}: {folder.name}", flush=True)
        return motion, video

    print(f"Recovering {model} {role} from {path}", flush=True)
    folder.parent.mkdir(parents=True, exist_ok=True)
    # Always run in a fresh directory. Neither upstream repo can reuse stale predictions.
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        job = Path(tmp) / "run"
        job.mkdir()
        clip = job / f"{role}.mp4"
        execute("ffmpeg", "-loglevel", "error", "-i", path, "-an", "-vf", "fps=30",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", clip)
        if model == "gvhmr":
            execute(sys.executable, "tools/demo/demo.py", "--video", clip, "--output_root", job,
                    *([] if args.moving_camera else ["-s"]), cwd=ROOT / "GVHMR")
        else:
            # FlowHMR's CLI hardcodes OUTPUT_ROOT. Override it only in the child process.
            cli = "import sys,run_v2m_demo_generation as demo; demo.OUTPUT_ROOT=sys.argv.pop(1); demo.main()"
            execute(args.flow_python, "-u", "-c", cli, job, clip, "--static_camera",
                    "--sam_chunk_size", "4", cwd=ROOT / "FlowHMR")
            execute(sys.executable, ROOT / "flow_to_smplx.py", job, role)
        if not all((job / f.relative_to(folder)).is_file() for f in required):
            raise RuntimeError(f"Incomplete {model} output for {role}")
        old = Path(tmp) / "previous"
        if folder.exists():
            folder.rename(old)
        try:
            job.rename(folder)
        except OSError:
            if old.exists():
                old.rename(folder)
            raise
    return motion, video


# Keep the three files GauHuman reads, even if the motion cache is refreshed later.
def save_motion(source, destination):
    for name in ("hmr4d_results.pt", "0_input_video.mp4", "preprocess/bbx.pt"):
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / name, target)


def grade_pair(args, model):
    # Group selection already ran GVHMR on the chosen boxes. Running it again loses the IDs.
    if args.selected:
        teacher, tv = inputs(args.selected, "teacher", model)
        student, sv = inputs(args.selected, "student", model)
    else:
        teacher, tv = recover(args, model, "teacher", args.teacher)
        student, sv = recover(args, model, "student", args.student)
        if args.save_motion and model == "gvhmr":
            save_motion(teacher.parent, args.output / "motion/teacher")
            save_motion(student.parent, args.output / "motion/student")

        if args.save_motion and model == "flowhmr":
            # Keep the tracked boxes alongside the same trimmed frames as the SMPL-X poses.
            for role, motion in (("teacher", teacher), ("student", student)):
                dest = args.output / "flow_tracks"
                dest.mkdir(parents=True, exist_ok=True)
                shutil.copy2(motion.parent / role / f"{role}_bbox.npz", dest)

    out = args.output / model
    execute(sys.executable, ROOT / "evaluate_poses_GVHMR.py", "--assets-root", ROOT,
            "--teacher", teacher, "--student", student, "--teacher-video", tv,
            "--student-video", sv, "--checkpoint", args.checkpoint,
            "--offset", args.offset, "--output", out)
    report = json.loads((out / "summary.json").read_text())
    print(f"{model}: {report['total']:.2f}/100, {report['matched_frames']} pairs, {out}", flush=True)
    if args.choreography:
        execute(sys.executable, ROOT / "grade_choreography.py", out, "--checkpoint", args.checkpoint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", type=Path)
    parser.add_argument("--student", type=Path)
    parser.add_argument("--selected", type=Path, help="Folder containing both selected GVHMR tracks")
    parser.add_argument("--moving-camera", action="store_true", help="Estimate camera motion with GVHMR")
    parser.add_argument("--save-motion", action="store_true", help="Keep GVHMR inputs for GauHuman")
    parser.add_argument("--redo-teacher", action="store_true", help="Force new teacher predictions")
    parser.add_argument("--choreography", action="store_true", help="Also save a separate choreography score")
    parser.add_argument("--model", choices=(*MODELS, "both"), default="both")
    parser.add_argument("--offset", type=int, default=0, help="Student minus teacher, in 30 fps frames")
    parser.add_argument("--output", type=Path, default=ROOT / "results/pipeline")
    parser.add_argument("--cache", type=Path, default=ROOT / ".motion_cache")
    parser.add_argument("--checkpoint", type=Path)
    sibling = Path(sys.prefix).parent / "flowhmr/bin/python"
    parser.add_argument("--flow-python", default=os.getenv("FLOWHMR_PYTHON", str(sibling if sibling.exists() else sys.executable)))
    args = parser.parse_args()
    if args.moving_camera and args.model != "gvhmr":
        parser.error("Moving cameras require --model gvhmr")
    if args.selected:
        if args.model != "gvhmr" or args.teacher or args.student or args.redo_teacher:
            parser.error("Use --selected with --model gvhmr and no input videos or teacher refresh")
        args.selected = args.selected.expanduser().resolve()
        for role in ("teacher", "student"):
            for path in inputs(args.selected, role, "gvhmr"):
                if not path.is_file():
                    parser.error(f"Missing selected dancer file: {path}")
    elif not (args.teacher and args.student):
        parser.error("Provide --teacher and --student")
    if not args.checkpoint:
        paths = [ROOT / "checkpoints" / CHECKPOINT, ROOT.parent.parent / "pose_eval/checkpoints" / CHECKPOINT]
        args.checkpoint = next((p for p in paths if p.is_file()), paths[0])
    for field in ("teacher", "student", "checkpoint", "cache", "output"):
        path = getattr(args, field)
        if path:
            setattr(args, field, path.expanduser().resolve())
    for f in (args.teacher, args.student, args.checkpoint):
        if f and not f.is_file():
            parser.error(f"Missing input: {f}")
    if not shutil.which("ffmpeg"):
        parser.error("Install ffmpeg and add it to PATH")
    if os.sep in args.flow_python:
        args.flow_python = str(Path(args.flow_python).expanduser().resolve())

    # Preserve successful results if one of the two external inference jobs fails.
    failed = []
    for model in MODELS if args.model == "both" else (args.model,):
        try:
            grade_pair(args, model)
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            print(f"{model} failed: {exc}", file=sys.stderr)
            failed.append(model)
    if failed:
        raise SystemExit("Failed: " + ", ".join(failed))


if __name__ == "__main__":
    main()
