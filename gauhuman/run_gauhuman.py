"""Build a GauHuman avatar from one GVHMR video and render the grader's errors on it.

Usage: python run_gauhuman.py --gvhmr-dir <GVHMR output>/student --name <name> [--grade-dir <grader results>]

Steps (a step whose output exists is skipped; --redo STEP reruns it and the steps that use its output):
  prepare  frames and GVHMR fits for GauHuman          prepare_gvhmr.py
  masks    person masks with SAM 2.1                   sam2_masks.py
  check    masks vs. body fit overlay -> check.png     check_gvhmr_data.py
  train    the avatar                                  GauHuman's train.py
  render   held-out frames + PSNR/SSIM/LPIPS -> gif    GauHuman's render.py
  errors   grader errors as highlights -> errors.mp4   render_errors.py
Results go to results/<name>/. Use a new --name when you change the video or settings.
Teacher and student side by side: run_together.py, after running this for both.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

# setup_gauhuman.py clones GauHuman next to this file.
HERE = Path(__file__).resolve().parent
REPO = HERE / "GauHuman"

# The steps in the order they run, and the flags GauHuman needs for SMPL-X avatars.
STEPS = ["prepare", "masks", "check", "train", "render", "errors"]
FLAGS = ["--motion_offset_flag", "--smpl_type", "smplx", "--actor_gender", "neutral"]


# Print a command and run it inside the GauHuman checkout, stopping if it fails.
def run(*cmd):
    print("\n$", *cmd, flush=True)
    subprocess.run([str(c) for c in cmd], cwd=REPO, check=True)


# Save the held-out frames as a GIF: the video frame on the left, GauHuman's render on the right.
def make_gif(render_dir, gif):
    # Put each video frame next to its render, at half size to keep the GIF small.
    frames = []
    for gt, ours in zip(sorted(render_dir.glob("gt/*.png")), sorted(render_dir.glob("renders/*.png"))):
        gt, ours = Image.open(gt).convert("RGB"), Image.open(ours).convert("RGB")
        both = Image.new("RGB", (gt.width * 2, gt.height))
        both.paste(gt)
        both.paste(ours, (gt.width, 0))
        frames.append(both.reduce(2))
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=200, loop=0)


# Run each step whose output is missing and save the results in results/<name>/.
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--gvhmr-dir", type=Path, help="has hmr4d_results.pt, 0_input_video.mp4, preprocess/bbx.pt")
    source.add_argument("--flowhmr", type=Path,
                        help="<role>_smplx.npz from the grader's FlowHMR results, with <role>_rgb.mp4 next to it")
    ap.add_argument("--name", required=True, help="e.g. practice_01_student")
    ap.add_argument("--grade-dir", type=Path, help="grader results with details.npz, for the errors step")
    ap.add_argument("--scale", type=float, default=1.0, help="image scale; 0.5 is faster and uses less memory")
    ap.add_argument("--start", type=int, default=-1, help="first frame (-1: longest stretch with the whole body in view)")
    ap.add_argument("--end", type=int, default=-1, help="last frame (-1: automatic)")
    ap.add_argument("--max-overlap", type=float, default=0.15,
                    help="group videos: skip frames where someone covers more than this share of the dancer's box")
    ap.add_argument("--iterations", type=int, default=1200)
    ap.add_argument("--redo", choices=STEPS)
    a = ap.parse_args()

    # Locate the prepared data, the trained model and its renders inside GauHuman, and the results folder.
    py = sys.executable
    data = REPO / "data/gvhmr" / a.name  # 'gvhmr' in the path makes GauHuman use our loader
    model = REPO / "output/gvhmr" / a.name
    renders = model / f"test/ours_{a.iterations}"
    out = HERE / "results" / a.name
    out.mkdir(parents=True, exist_ok=True)

    if a.gvhmr_dir:
        motion = a.gvhmr_dir.resolve()
        video = motion / "0_input_video.mp4"
    else:
        motion = a.flowhmr.resolve()
        video = next(motion.parent.glob(motion.name.removesuffix("_smplx.npz") + "_rgb.*"), None)
        if not motion.name.endswith("_smplx.npz") or video is None:
            sys.exit(f"Expected the grader's <role>_smplx.npz with <role>_rgb.mp4 next to it, got {motion}")

    # Record where this dancer's GVHMR folder is, for run_together.py.
    (out / "gvhmr_dir.txt").write_text(str(motion))

    # Run a step if asked to, if its output is missing, or if a step it depends on just ran.
    redo = False
    def todo(step, done, others_depend=False):
        nonlocal redo
        now = redo or step == a.redo or not done
        redo = redo or (now and others_depend)
        return now

    # Save the training and test frames with GVHMR's fits.
    if todo("prepare", (data / "gvhmr_smplx.npz").exists(), others_depend=True):
        shutil.rmtree(data, ignore_errors=True)
        frames = ["--scale", a.scale, "--start", a.start, "--end", a.end]
        if a.gvhmr_dir:
            run(py, HERE / "prepare_gvhmr.py", motion, data, *frames, "--max_overlap", a.max_overlap)
        else:
            run(py, HERE / "prepare_flowhmr.py", motion, video, data, *frames)

    # Mask the dancer in each frame with SAM 2.1.
    masks_done = len(list(data.glob("mask/*.png"))) == len(list(data.glob("sam_frames/*.jpg")))
    if todo("masks", masks_done, others_depend=True):
        run(py, HERE / "sam2_masks.py", data)

    # Draw the masks over the body fits to check that they line up.
    if todo("check", (out / "check.png").exists()):
        run(py, HERE / "check_gvhmr_data.py", data, out / "check.png")

    # Train the avatar from scratch.
    if todo("train", (model / f"point_cloud/iteration_{a.iterations}").exists(), others_depend=True):
        shutil.rmtree(model, ignore_errors=True)
        run(py, "train.py", "-s", data, "--eval", "--exp_name", f"gvhmr/{a.name}", *FLAGS,
            "--iterations", a.iterations, "--test_iterations", a.iterations)

    # Render the held-out frames and save them next to the video frames as a GIF.
    if todo("render", (out / "gauhuman.gif").exists()):
        run(py, "render.py", "-m", model, *FLAGS, "--iteration", a.iterations, "--skip_train")
        make_gif(renders, out / "gauhuman.gif")

    # Render the grader's errors on the avatar, if grader results were given.
    if a.grade_dir and todo("errors", (out / "errors.mp4").exists()):
        run(py, HERE / "render_errors.py", "-m", model, "--grade-dir", a.grade_dir.resolve(),
            "--video", video, "--out", out / "errors.mp4")
    print("\nResults in", out)


if __name__ == "__main__":
    main()
