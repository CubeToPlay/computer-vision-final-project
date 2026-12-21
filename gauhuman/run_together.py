"""Teacher and student avatars side by side in one scene, each dancing the motion from their own video.

Usage: python run_together.py --teacher <name> --student <name> [--grade-dir <grader results>] [--iterations 1200]
Run run_gauhuman.py for both names first (same --iterations). With --grade-dir, frames are paired the way the
grader paired them (its --offset) and the student is tinted red where the grader found a body part over 20 deg
off; without it, both videos are assumed to start at the same moment.
Writes side_by_side.mp4, preview.gif and still.jpg to results/<teacher>_vs_<student>/.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

from run_gauhuman import HERE, REPO, run


# Read the grader's offset: how many frames after each teacher frame it took the student frame.
def grader_offset(grade_dir):
    d = np.load(grade_dir / "details.npz")
    offsets = np.unique(d["student_frames"] - d["teacher_frames"])
    if len(offsets) != 1:
        sys.exit(f"Expected one fixed offset between teacher and student frames in {grade_dir / 'details.npz'}.")
    return int(offsets[0])


# Render the teacher's and student's avatars side by side, unless they were already rendered this way.
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", required=True, help="the teacher's --name from run_gauhuman.py")
    ap.add_argument("--student", required=True, help="the student's --name from run_gauhuman.py")
    ap.add_argument("--grade-dir", type=Path,
                    help="grader results with details.npz, to pair frames the way it did and tint the student")
    ap.add_argument("--iterations", type=int, default=1200)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()

    # Find each dancer's trained avatar and the GVHMR folder their motion comes from.
    avatars, motions, trained = [], [], []
    for name in (a.teacher, a.student):
        model, source = REPO / "output/gvhmr" / name, HERE / "results" / name / "gvhmr_dir.txt"
        ply = model / f"point_cloud/iteration_{a.iterations}/point_cloud.ply"
        if not ply.exists() or not source.exists():
            sys.exit(f"No avatar {name!r} trained for {a.iterations} iterations. "
                     f"Run run_gauhuman.py --name {name} --iterations {a.iterations} first.")
        avatars.append(model)
        motions.append(source.read_text().strip())
        trained.append(int(ply.stat().st_mtime))

    # Pair the frames the way the grader did and tint the student by its errors, or assume both videos start
    # at the same moment.
    offset = grader_offset(a.grade_dir) if a.grade_dir else 0
    grade = ["--grade_dir", a.grade_dir.resolve()] if a.grade_dir else []

    # Stop if the same avatars, motions, offset and grade were already rendered.
    # trained, graded = when each avatar and the grader's results were saved, so redoing either renders again
    out = HERE / "results" / f"{a.teacher}_vs_{a.student}"
    graded = int((a.grade_dir / "details.npz").stat().st_mtime) if a.grade_dir else None
    settings = dict(motions=motions, trained=trained, iterations=a.iterations, offset=offset, graded=graded)
    info = out / "settings.json"
    if not a.redo and (out / "side_by_side.mp4").exists() and info.exists() and json.loads(info.read_text()) == settings:
        print("Already rendered with these settings (--redo to render again):", out)
        return

    # Render both avatars in one scene and save the settings used.
    shutil.rmtree(out, ignore_errors=True)
    run(sys.executable, HERE / "render_together.py", "--left", avatars[0], "--right", avatars[1],
        "--left_gvhmr", motions[0], "--right_gvhmr", motions[1], "--iteration", a.iterations, "--offset", offset,
        *grade, "--out", out)
    info.write_text(json.dumps(settings, indent=1))
    print("\nResults in", out)


if __name__ == "__main__":
    main()
