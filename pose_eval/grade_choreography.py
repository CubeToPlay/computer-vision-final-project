"""Add a choreography score to an existing GVHMR or FlowHMR comparison."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import uniform_filter1d
from scipy.spatial.transform import Rotation

from evaluate_poses_GVHMR import angle, bones, embed, encoder, rotation_errors
from run_pipeline import CHECKPOINT, ROOT

WINDOW = 3
WRISTS = [19, 20]  # Body pose excludes the pelvis.


# Estimate one relative heading for the clip. A turn in the middle still counts.
def heading_correction(teacher, student):
    forward = teacher[:, [0, 2], 2]
    other = student[:, [0, 2], 2]
    valid = (np.linalg.norm(forward, axis=1) > 0.2) & (np.linalg.norm(other, axis=1) > 0.2)
    if not valid.any():
        return 0.0

    yaw = np.arctan2(*forward[valid].T) - np.arctan2(*other[valid].T)
    # Unwrap around the circular mean before taking the median near +/-180 degrees.
    center = np.angle(np.mean(np.exp(1j * yaw)))
    residual = np.angle(np.exp(1j * (yaw - center)))
    return np.angle(np.exp(1j * (center + np.median(residual))))


# Keep full credit through 10 degrees, then fall smoothly to half credit at 35 degrees.
# Wrist orientation reaches half credit at 25 degrees to preserve deliberate hand gestures.
def angular_score(errors):
    widths = np.full(21, 25.0)
    widths[WRISTS] = 15.0
    return 100 * np.exp2(-np.square(np.maximum(errors - 10, 0) / widths))


# Find one ordered student frame per teacher frame, starting from the baseline alignment.
# A step can repeat a frame or skip one, but it cannot go backwards or jump across a beat.
def align(teacher, student):
    n = len(teacher)
    frames = np.arange(n)
    shifts = np.arange(-WINDOW, WINDOW + 1)
    candidates = frames[:, None] + shifts
    costs = np.full(candidates.shape, np.inf)
    for col, shift in enumerate(shifts):
        valid = (candidates[:, col] >= 0) & (candidates[:, col] < n)
        if valid.any():
            delta = rotation_errors(teacher[valid], student[candidates[valid, col]])
            costs[valid, col] = np.minimum(delta, 60).mean(axis=1) + 0.35 * abs(shift)

    # Compare 11 consecutive poses so an isolated matching pose cannot drive a timing change.
    # Near the ends, average only over frames covered by both recordings.
    valid = np.isfinite(costs)
    smooth = uniform_filter1d(np.where(valid, costs, 0), 11, axis=0)
    coverage = uniform_filter1d(valid.astype(float), 11, axis=0)
    costs[valid] = smooth[valid] / coverage[valid]

    # Charge a small cost for changing tempo. Anchor the start and end of the matched interval.
    step = np.abs(shifts[:, None] - shifts[None, :])
    penalty = np.where(step <= 1, 1.5 * step, np.inf)
    previous = np.zeros_like(candidates)
    costs[0, shifts != 0] = np.inf
    for i in range(1, n):
        options = costs[i - 1, :, None] + penalty
        previous[i] = options.argmin(axis=0)
        costs[i] += options.min(axis=0)

    match = np.empty(n, dtype=int)
    col = WINDOW
    for i in range(n - 1, -1, -1):
        match[i] = candidates[i, col]
        col = previous[i, col]
    return match


# Center each dancer on their own typical pose to reduce persistent posture differences.
def pose_scores(tracks, rotations, match, checkpoint, fallback):
    source = next(ROOT.glob("[Pp]ose[Ss]cript/src"))
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    model, count = encoder(checkpoint, "cpu")
    centered = []
    for body, root in zip(tracks, rotations):
        data = {"smpl_params_global": {"body_pose": torch.from_numpy(body)}}
        values = torch.nn.functional.normalize(embed(data, root, model, count, "cpu"), dim=-1).double()
        centered.append(values - values.mean(dim=0))

    a, b = centered[0], centered[1][match]
    stable = (a.norm(dim=1) > 1e-8) & (b.norm(dim=1) > 1e-8)
    similarity = torch.nn.functional.cosine_similarity(a, b).clamp(0, 1).numpy()
    # A held pose can have zero centered magnitude. Use its geometry in that case.
    return np.where(stable.numpy(), 100 * similarity, fallback), int((~stable).sum())


def grade_folder(folder, checkpoint):
    with np.load(folder / "details.npz", allow_pickle=False) as archive:
        details = dict(archive)
    baseline = json.loads((folder / "summary.json").read_text())
    tracks, rotations, vectors = [], [], []
    for role in ("teacher", "student"):
        indices = details[role + "_frames"]
        with np.load(folder / f"{role}_smplx.npz", allow_pickle=False) as motion:
            pose = motion["global_fullpose"][indices]
        tracks.append(pose[:, 1:22].copy())
        rotations.append(Rotation.from_rotvec(pose[:, 0]).as_matrix())
        vectors.append(bones(details[role + "_joints"][indices]))

    match = align(*tracks)
    yaw = heading_correction(rotations[0], rotations[1][match])
    first = np.arctan2(rotations[0][0, 0, 2], rotations[0][0, 2, 2])
    for i, correction in enumerate((-first, yaw - first)):
        turn = Rotation.from_euler("y", correction).as_matrix()
        rotations[i] = turn @ rotations[i]
        vectors[i] = vectors[i] @ turn.T

    ae = rotation_errors(tracks[0], tracks[1][match])
    be = angle(vectors[0], vectors[1][match])
    ag = angular_score(ae).mean(axis=1)
    bg = angular_score(be).mean(axis=1)
    ps, fallback = pose_scores(tracks, rotations, match, checkpoint, (ag + bg) / 2)
    total = 0.35 * ps + 0.35 * ag + 0.30 * bg

    # Match the viewer, error highlights and exported frame numbers to this alignment.
    shift = match - np.arange(len(match))
    for key in ("student_frames", "student_source_frames"):
        details[key] = details[key][match]
    details.update(angle_errors=ae, bone_errors=be, timing_shift_frames=shift)
    scores = dict(angle_error_deg=ae.mean(1), bone_error_deg=be.mean(1), pose_score=ps,
                  angle_score=ag, bone_score=bg, total=total)
    report = {key: float(values.mean()) for key, values in scores.items()}
    report.update(grading="choreography", model=baseline["model"], baseline_total=baseline["total"],
                  matched_frames=len(match), offset_frames=baseline["offset_frames"],
                  max_shift_frames=WINDOW, alignment_context_frames=11, mean_absolute_shift_frames=float(np.abs(shift).mean()),
                  heading_correction_deg=float(np.degrees(yaw)), geometry_fallback_frames=fallback,
                  pose_metric="per_dancer_centered", weights=[0.35, 0.35, 0.30])
    columns = dict(teacher_frame=details["teacher_frames"], student_frame=details["student_frames"],
                   timing_shift_frames=shift, **scores)

    # Publish only the extension's files. Never rewrite the baseline or the source motion.
    out = folder / "choreography"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        np.savez_compressed(stage / "details.npz", **details)
        np.savetxt(stage / "frame_scores.csv", np.column_stack(list(columns.values())),
                   delimiter=",", header=",".join(columns), comments="")
        (stage / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        for name in ("details.npz", "frame_scores.csv", "summary.json"):
            (stage / name).replace(out / name)
    print(f"{folder.name} baseline {baseline['total']:.2f}, choreography {total.mean():.2f} -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Model folder with baseline scores and both SMPL-X tracks")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    paths = [ROOT / "checkpoints" / CHECKPOINT, ROOT.parent.parent / "pose_eval/checkpoints" / CHECKPOINT]
    checkpoint = args.checkpoint or next((p for p in paths if p.is_file()), paths[0])
    grade_folder(args.folder.resolve(), checkpoint)
