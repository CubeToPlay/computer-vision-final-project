"""Pick the teacher, the student, or both in a video with several people, and run GVHMR on them.

    python select_dancer.py find VIDEO
        numbers everyone: <VIDEO folder>/<VIDEO name>_people/people.jpg and everyone.mp4
    python select_dancer.py pick VIDEO --output DIR [--teacher NUMBERS] [--student NUMBERS]
        writes DIR/teacher and/or DIR/student (0_input_video.mp4, preprocess/bbx.pt, hmr4d_results.pt)

NUMBERS: the dancer's number in people.jpg. If the tracker lost the dancer and gave them a new
number when it found them again, type all their numbers, separated by commas.
    python select_dancer.py pick group.mp4 --output OUT --teacher 2 --student "5, 11"

Run in GVHMR's environment. VIDEO must be 30 fps (ffmpeg -i in.mov -vf fps=30 out.mp4).
"""
import argparse
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import torch

import tracking

# Stand in for PyTorch3D's compiled part when it is missing, as run_gvhmr.py does.
# pick uses GVHMR's box helper, whose imports load PyTorch3D but never call its compiled part.
try:
    import pytorch3d._C
except ImportError:
    _C = types.ModuleType("pytorch3d._C")
    _C.EPS, _C.MAX_UINT = 1e-6, 2**32 - 1
    sys.modules["pytorch3d._C"] = _C


# Number everyone in the video so the teacher and student can be picked.
# Saves tracks.npy, people.jpg and everyone.mp4 in <VIDEO name>_people/ next to the video.
def find_dancers(video, people_dir, use_sam=True):
    # GVHMR's folder holds the YOLO checkpoint.
    from hmr4d import PROJ_ROOT

    # Stop unless the video is 30 fps, which GVHMR requires.
    n_frames, _, _, fps = tracking.video_info(video)
    if abs(fps - tracking.GVHMR_FPS) > 0.5:
        sys.exit(f"{video} is {fps:.1f} fps; GVHMR needs 30: ffmpeg -i {video} -vf fps=30 out.mp4")

    # Track everyone, choose the group frame and put swapped track IDs back.
    people_dir.mkdir(parents=True, exist_ok=True)
    detections = tracking.track_everyone(video, PROJ_ROOT / "inputs/checkpoints/yolo/yolov8x.pt")
    ref_frame = tracking.best_group_frame(detections, n_frames)
    if use_sam:
        detections = tracking.fix_id_switches_with_sam(video, detections, ref_frame,
                                                       people_dir / "sam_frames")

    # Save the tracks for pick, and the picture and video to choose from.
    np.save(people_dir / "tracks.npy", detections)
    dancers = tracking.save_dancer_ids(video, detections, people_dir / "people.jpg", ref_frame)
    tracking.write_everyone_video(video, detections, people_dir / "everyone.mp4")

    # Display each person's number, share of the video and time on screen.
    for person in dancers:
        start, end = person["first"] / tracking.GVHMR_FPS, person["last"] / tracking.GVHMR_FPS
        print(f"#{person['id']}: in {person['share']:.0%} of the video ({start:.1f}-{end:.1f} s)")
    print(f"Look at {people_dir / 'people.jpg'} and {people_dir / 'everyone.mp4'}, then run pick.")


# Save each picked dancer's boxes where GVHMR looks for them, then run GVHMR on them.
# typed = the numbers typed per role, e.g. {"teacher": "3", "student": "1, 8"}
def pick_dancers(video, run_dir, tracks_file, typed, static_cam=True):
    from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy

    # Read the typed numbers and reject a number given to both the teacher and the student.
    detections = np.load(tracks_file)
    n_frames, *_ = tracking.video_info(video)
    role_track_ids = {role: tracking.parse_track_ids(text) for role, text in typed.items()}
    if set(role_track_ids.get("teacher", [])) & set(role_track_ids.get("student", [])):
        sys.exit("The teacher and the student were given the same number.")

    role_boxes = {}
    for role, track_ids in role_track_ids.items():
        # Build the dancer's box in every frame, and everyone else's boxes for the GauHuman stage.
        role_dir = run_dir / role
        dancer_xyxy, seen = tracking.dancer_boxes(detections, track_ids, n_frames)
        others_xyxy, others_id = tracking.neighbour_boxes(detections, track_ids, dancer_xyxy)

        # Delete what GVHMR made from an earlier pick, since it reuses any files it finds.
        shutil.rmtree(role_dir / "preprocess", ignore_errors=True)
        (role_dir / "hmr4d_results.pt").unlink(missing_ok=True)

        # Save the boxes as preprocess/bbx.pt so GVHMR uses them instead of choosing a person itself.
        # bbx_xys is GVHMR's square crop around the dancer, 1.2 times larger than the box.
        (role_dir / "preprocess").mkdir(parents=True)
        shutil.copy(video, role_dir / "0_input_video.mp4")
        bbx_xyxy = torch.from_numpy(dancer_xyxy)
        torch.save({"bbx_xyxy": bbx_xyxy,
                    "bbx_xys": get_bbx_xys_from_xyxy(bbx_xyxy, base_enlarge=1.2).float(),
                    "seen": torch.from_numpy(seen),
                    "others_xyxy": torch.from_numpy(others_xyxy),
                    "others_id": torch.from_numpy(others_id)}, role_dir / "preprocess/bbx.pt")
        role_boxes[role.capitalize()] = (dancer_xyxy, seen)
        print(f"{role}: {typed[role]}, found in {seen.mean():.0%} of the video -> {role_dir}")

    # Save a video to check that each box stays on its person.
    tracking.write_picked_video(video, role_boxes, run_dir / "picked.mp4")
    print(f"Check that each box stays on its person: {run_dir / 'picked.mp4'}")

    # Run GVHMR on each role's folder. --static_cam skips camera tracking.
    run_gvhmr = Path(__file__).resolve().with_name("run_gvhmr.py")
    for role in role_track_ids:
        subprocess.run([sys.executable, run_gvhmr, run_dir / role, *(["--static_cam"] if static_cam else [])],
                       check=True)


def main():
    parser = argparse.ArgumentParser(description="Pick the teacher and/or student and run GVHMR on them.")
    commands = parser.add_subparsers(dest="command", required=True)
    find_cmd = commands.add_parser("find", help="number everyone in the video")
    find_cmd.add_argument("video", type=Path)
    find_cmd.add_argument("--no-sam", action="store_true",
                          help="skip SAM 2.1 (faster, but crossing dancers can switch numbers)")
    pick_cmd = commands.add_parser("pick",
                                   help="choose the teacher and/or student and run GVHMR on them")
    pick_cmd.add_argument("video", type=Path)
    pick_cmd.add_argument("--output", type=Path, required=True, help="e.g. GVHMR/outputs/<RUN>")
    pick_cmd.add_argument("--teacher", help="the teacher's number(s) from people.jpg")
    pick_cmd.add_argument("--student", help="the student's number(s) from people.jpg")
    pick_cmd.add_argument("--moving-camera", action="store_true",
                          help="the camera pans, zooms or is handheld")
    args = parser.parse_args()

    # Keep find's files in <VIDEO name>_people/ next to the video, where pick looks for them.
    people_dir = args.video.parent / f"{args.video.stem}_people"
    if args.command == "find":
        find_dancers(args.video, people_dir, use_sam=not args.no_sam)
        return

    # Ensure at least one role is given and find has saved tracks.npy.
    typed = {role: text for role, text in (("teacher", args.teacher), ("student", args.student)) if text}
    if not typed:
        parser.error("give --teacher, --student or both")
    if not (people_dir / "tracks.npy").exists():
        sys.exit(f"Run `python select_dancer.py find {args.video}` first.")
    pick_dancers(args.video, args.output, people_dir / "tracks.npy", typed,
                 static_cam=not args.moving_camera)


if __name__ == "__main__":
    main()
