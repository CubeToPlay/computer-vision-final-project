import argparse, sys, json
import smplx
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from scipy.spatial.transform import Rotation

if __package__:
    from .cam_utils import project
    from .gauhuman_io import export_motion, save_bundle
else:
    from cam_utils import project
    from gauhuman_io import export_motion, save_bundle

# Resolve model assets relative to this checkout, regardless of the launch directory.
ROOT = Path(__file__).resolve().parents[1]


def find_assets():
    # Support both a fresh team checkout and the original sibling pose_eval directory.
    locations = [ROOT / "pose_eval", ROOT, ROOT.parent / "pose_eval"]
    return next((path for path in locations if (path / "GVHMR").is_dir()), locations[0])


# The first 22 joints of the SMPL-X skeleton.
NAMES = [
    "pelvis",          # 0
    "left_hip",        # 1
    "right_hip",       # 2
    "spine1",          # 3
    "left_knee",       # 4
    "right_knee",      # 5
    "spine2",          # 6
    "left_ankle",      # 7
    "right_ankle",     # 8
    "spine3",          # 9
    "left_foot",       # 10
    "right_foot",      # 11
    "neck",            # 12
    "left_collar",     # 13
    "right_collar",    # 14
    "head",            # 15
    "left_shoulder",   # 16
    "right_shoulder",  # 17
    "left_elbow",      # 18
    "right_elbow",     # 19
    "left_wrist",      # 20
    "right_wrist",     # 21
]

# Parent joint indices defining the SMPL-X kinematic tree.
# P[i] gives the index of the parent of joint i.
# Pelvis is the root joint with no parent (idx -1)
P = np.array([
    -1,     # Pelvis
     0,     # Left hip -> Pelvis
     0,     # Right hip -> Pelvis
     0,     # Spine1 -> Pelvis
     1,     # Left knee -> Left hip
     2,     # Right knee -> Right hip
     3,     # Spine2 -> Spine1
     4,     # Left ankle -> Left knee
     5,     # Right ankle -> Right knee
     6,     # Spine3 -> Spine2
     7,     # Left foot -> Left ankle
     8,     # Right foot -> Right ankle
     9,     # Neck -> Spine3
     9,     # Left collar -> Spine3
     9,     # Right collar -> Spine3
    12,     # Head -> Neck
    13,     # Left shoulder -> Left collar
    14,     # Right shoulder -> Right collar
    16,     # Left elbow -> Left shoulder
    17,     # Right elbow -> Right shoulder
    18,     # Left wrist -> Left elbow
    19,     # Right wrist -> Right elbow
])


def load(path):
    # Only use trusted motion results and PoseScript checkpoints.
    return torch.load(path, map_location="cpu", weights_only=False)


# Compare the 21 local SMPL-X rotations, including both wrists and excluding the pelvis.
def rotation_errors(teacher, student):
    teacher = teacher.reshape(-1, 21, 3)
    student = student.reshape(-1, 21, 3)

    if teacher.shape != student.shape:
        raise ValueError("Expected one student pose per teacher pose")

    teacher_rot = Rotation.from_rotvec(teacher.reshape(-1, 3))
    student_rot = Rotation.from_rotvec(student.reshape(-1, 3))

    # Measure the shortest rotation between each pair of orientations in degrees.
    relative_rot = teacher_rot.inv() * student_rot
    return np.degrees(relative_rot.magnitude()).reshape(len(teacher), 21)


# Compare corresponding bone directions independently of limb length.
def angle(a, b):
    cross = np.linalg.norm(np.cross(a, b), axis=-1)
    dot = np.sum(a * b, axis=-1)
    return np.degrees(np.arctan2(cross, dot))


# Subtract each parent joint from its child to obtain 21 bone vectors.
def bones(j):
    return j[:, 1:] - j[:, P[1:]]


# Remove translation and initial yaw while preserving turns during the dance.
def normalize(j, R, start=0):
    forward = R[start, :, 2]
    heading = np.arctan2(forward[0], forward[2])
    H = Rotation.from_rotvec([0, -heading, 0]).as_matrix()
    return (j - j[:, :1]) @ H.T, H @ R


# Reconstruct 3D skeletal joints from GVHMR's SMPL-X parameters.
# data = GVHMR results
# model = SMPL-X body model
# returns shape (T, 22,3)
def reconstruct(data, model, device, key, vertices=None):
    p = data[key]
    n = len(p["body_pose"])

    reconstructed_joints = []
    model_defaults = {
        "left_hand_pose": 45, "right_hand_pose": 45, "expression": 10,
        "jaw_pose": 3, "leye_pose": 3, "reye_pose": 3
    }
    with torch.no_grad():
        for i in range(0, n, 64):
            batch_params = {}
            for name, value in p.items():
                if not isinstance(value, torch.Tensor):
                    continue
                if value.shape[0] == n:
                    batch = value[i:i + 64]
                else:
                    batch = value.expand(n, *value.shape[1:])[i:i + 64]

                batch_params[name] = batch.to(device).float()

            # Supply neutral hands and face for each frame in the current batch.
            zeros = batch_params["body_pose"].new_zeros
            for name, size in model_defaults.items():
                batch_params.setdefault(name, zeros((len(batch_params["body_pose"]), size)))

            output = model(**batch_params)
            if vertices is not None:
                vertices.extend(output.vertices.cpu().numpy())
            joints = output.joints[:, :22]
            reconstructed_joints.append(joints.cpu().numpy())

    # Reassemble the batches into the complete motion sequence.
    return np.concatenate(reconstructed_joints)


# Load the pretrained PoseScript encoder.
def encoder(path, device):
    from text2pose.encoders.pose_encoder_decoder import PoseEncoder
    checkpoint = load(path)

    state = checkpoint.get(
        "model",
        checkpoint.get(
            "state_dict",
            checkpoint.get("model_state_dict", checkpoint)
        )
    )

    # Extract only the pose encoder weights.
    state_dict = {key.split("pose_encoder.", 1)[1]: value for key, value in state.items() if "pose_encoder." in key}
    if not state_dict:
        state_dict = state

    # Identify the fully connected layers
    linear = [value for key, value in state_dict.items() if key.startswith("encoder.") and key.endswith(".weight") and value.ndim == 2]
    if not linear:
        raise ValueError(
            "Cannot identify PoseScript encoder weights"
        )

    count = state_dict["encoder.1.weight"].numel() // 3
    model = PoseEncoder(
        num_body_joints=count,
        num_neurons=linear[0].shape[0],
        num_neurons_mini=linear[-1].shape[1],
        latentD=linear[-1].shape[0],
        role="retrieval"
    )

    model.load_state_dict(state_dict, strict=True)

    return model.to(device).eval(), count


# Generate PoseScript embeddings for every motion frame.
def embed(data, R, model, count, device):
    # Convert the aligned GVHMR root from Y-up to PoseScript's Z-up coordinates.
    C = Rotation.from_rotvec([np.pi / 2, 0, 0]).as_matrix()
    root = Rotation.from_matrix(C @ R).as_rotvec()

    # Local joint rotations already use the parent joint's coordinate system.
    body = data["smpl_params_global"]["body_pose"].reshape(-1, 21, 3).numpy()
    pose = np.concatenate([root[:, None], body], axis=1)

    if count < 22:
        raise ValueError("Unexpected PoseScript joint count")

    # Pad unused joints to match the checkpoint's input size.
    pose = np.pad(pose, ((0, 0), (0, count - 22), (0, 0)))
    embeddings = []
    with torch.no_grad():
        for batch in np.array_split(pose, max(1, (len(pose) + 127) // 128)):
            pose_tensor = torch.as_tensor(batch, dtype=torch.float32, device=device)
            embeddings.append(model(pose_tensor).cpu())

    return torch.cat(embeddings)


# Convert angular errors into discrete similarity scores.
# Angular error             Score
# --------------------------------
# 0 to 10 degrees            100
# >10 to 20 degrees           80
# >20 to 30 degrees           50
# >30 degrees                  0
def grade(err):
    return np.select([err <= 10, err <= 20, err <= 30], [100, 80, 50], default=0)

def draw_mesh(frame, vertices, faces, K):
    # Project the full SMPL-X surface using the camera for this frame.
    points = project(vertices[None], K)[0]
    triangles = vertices[faces]
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])

    # Keep visible faces and draw distant triangles first.
    front = np.einsum("ij,ij->i", normals, triangles[:, 0]) < 0
    valid = np.isfinite(points).all(axis=1) & (np.abs(points) < 1e6).all(axis=1)
    visible = np.flatnonzero(front & valid[faces].all(axis=1))
    depth = triangles[visible, :, 2].mean(axis=1)
    order = visible[np.argsort(depth)[::-1]]

    # Shade the mesh from above and blend it with the dancer.
    normals = normals[order]
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)
    light = np.array([-0.35, -0.6, -0.72], dtype=np.float32)
    shade = 0.38 + 0.62 * np.clip(normals @ light, 0, 1)
    colors = (shade[:, None] * [255, 219, 180]).astype(np.uint8).tolist()
    pixels = np.rint(points[faces[order]] * 16).astype(np.int32)
    surface = frame.copy()
    for triangle, color in zip(pixels, colors):
        cv2.fillConvexPoly(surface, triangle, color, shift=4)
    cv2.addWeighted(surface, 0.78, frame, 0.22, 0, dst=frame)


# Draw the projected SMPL-X skeleton onto a video frame.
def overlay(frame, xy, err=None):
    for k in range(1, 22):
        # Retrieve the parent and child joint coordinates.
        a = xy[P[k]]
        b = xy[k]

        if (not np.isfinite([a, b]).all() or np.max(np.abs([a, b])) > 1e6):
            continue

        # The teacher receives no displayed error.
        e = 0 if err is None else err[k - 1]

        # Determine the bone color based on angular error.
        if e <= 10:
            color = (60, 200, 60)
        elif e <= 20:
            color = (0, 180, 255)
        else:
            color = (0, 70, 255)

        # Draw the bone connecting the parent and child.
        cv2.line(frame, tuple(a.astype(int)), tuple(b.astype(int)), color, 2, cv2.LINE_AA)

        # Draw a circle at the child joint.
        cv2.circle(frame, tuple(b.astype(int)), 4, color, -1, cv2.LINE_AA)

    return frame

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Computational device")

    parser.add_argument("--teacher", required=True, help="Path to the teacher's motion results file")
    parser.add_argument("--student", required=True, help="Path to the student's motion results file")
    parser.add_argument("--teacher-video", required=True, help="Path to the teacher's processed video")
    parser.add_argument("--student-video", required=True, help="Path to the student's processed video")


    parser.add_argument("--checkpoint", required=True, help="Path to the pretrained PoseScript checkpoint")
    parser.add_argument("--pose-metric", choices=["raw", "centered"], default="centered", help="PoseScript similarity used for grading")

    parser.add_argument("--output", default="results", help="Directory for evaluation results")

    parser.add_argument("--assets-root", type=Path, default=find_assets(), help="Directory containing GVHMR and posescript")
    parser.add_argument("--offset", type=int, default=0, help="Student frame index minus teacher frame index")
    args = parser.parse_args()
    out = Path(args.output).resolve()

    out.mkdir(parents=True, exist_ok=True)


    print("[1/6] Loading SMPL-X motion...", flush=True)

    t = load(args.teacher)
    s = load(args.student)
    checkpoint = Path(args.checkpoint).resolve()
    videos = [str(Path(x).resolve()) for x in [args.teacher_video, args.student_video]]

    # Locate PoseScript and the neutral SMPL-X model without changing directories.
    assets = args.assets_root.expanduser().resolve()
    ps = next((assets / name for name in ["posescript", "PoseScript"]
               if (assets / name / "src" / "text2pose").is_dir()), None)
    models = assets / "GVHMR/inputs/checkpoints/body_models"
    if ps is None or not (models / "smplx/SMPLX_NEUTRAL.npz").is_file():
        raise FileNotFoundError(f"Check --assets-root {assets} for PoseScript and SMPLX_NEUTRAL.npz")

    sys.path.insert(0, str(ps / "src"))

    # Full hand vectors allow FlowHMR finger motion and default GVHMR hands.
    model = smplx.create(str(models), model_type="smplx", gender="neutral", ext="npz",
                         use_pca=False, flat_hand_mean=False).to(args.device).eval()


    print("[2/6] Reconstructing 3D joints...", flush=True)

    # Reconstruct world-space joints for geometric evaluation.
    world = [reconstruct(data, model, args.device, "smpl_params_global") for data in [t, s]]

    # Reconstruct camera-space joints for video visualization.
    vertices = [[], []]
    cam = [reconstruct(data, model, args.device, "smpl_params_incam", mesh)
           for data, mesh in zip([t, s], vertices)]

    # Project the camera-space joints onto the original videos.
    xy = [project(joints, data["K_fullimg"].numpy()) for joints, data in zip(cam, [t, s])]

    # Compensate for any frames dropped before a FlowHMR track starts.
    offset = args.offset + t.get("source_start", 0) - s.get("source_start", 0)
    i = np.arange(max(0, -offset), min(len(world[0]), len(world[1]) - offset))
    k = i + offset

    if not len(i):
        raise ValueError("No overlapping frames")

    # Use the first matched frame as the heading reference for each dancer.
    normalized = []
    for joints, data, start in zip(world, [t, s], [i[0], k[0]]):
        root_rotations = data["smpl_params_global"]["global_orient"].reshape(-1, 3).numpy()
        rotation_matrices = Rotation.from_rotvec(root_rotations).as_matrix()
        normalized.append(normalize(joints, rotation_matrices, start))


    print("[3/6] Loading PoseScript encoder...", flush=True)

    pose_encoder, count = encoder(checkpoint, args.device)


    print("[4/6] Encoding poses...", flush=True)

    # Generate PoseScript embeddings for the teacher and student.
    em = [embed(data, rotations, pose_encoder, count, args.device) for data, (_, rotations) in zip([t, s], normalized)]


    print("[5/6] Calculating frame scores...", flush=True)

    # Retrieve normalized 3D joint positions for corresponding frames.
    a = normalized[0][0][i]
    b = normalized[1][0][k]

    # Compare corresponding local joint rotations without the global root orientation.
    teacher_body = t["smpl_params_global"]["body_pose"].numpy()[i]
    student_body = s["smpl_params_global"]["body_pose"].numpy()[k]
    ae = rotation_errors(teacher_body, student_body)

    # Calculate angular differences between corresponding bone directions.
    be = angle(bones(a), bones(b))

    # Normalize pose embeddings to unit length.
    teacher_all = F.normalize(em[0], dim=-1)
    student_all = F.normalize(em[1], dim=-1)

    # Select embeddings corresponding to aligned frames.
    teacher_emb = teacher_all[i]
    student_emb = student_all[k]

    # Calculate raw cosine similarity between pose embeddings.
    raw = F.cosine_similarity(teacher_emb, student_emb, dim=-1).clamp(-1, 1).numpy()

    # Use the teacher's mean embedding as a reference for both sequences.
    center = teacher_all.mean(dim=0, keepdim=True)

    tc = teacher_emb - center
    sc = student_emb - center

    # Calculate centered cosine similarity to reduce the influence of shared features.
    centered = F.cosine_similarity(tc, sc, dim=-1).clamp(-1, 1).numpy()

    # Identify centered embeddings with near-zero magnitudes.
    valid = (tc.norm(dim=-1) > 1e-8) & (sc.norm(dim=-1) > 1e-8)

    # Fall back to raw cosine similarity when centered vectors have unreliable directions.
    if not valid.all():
        print(f"Warning: {(~valid).sum().item()} near-zero centered embedding pairs; "
              "using raw cosine for those frames.", flush=True)

        centered = np.where(valid.numpy(), centered, raw)

    # Select the embedding similarity metric specified by the user.
    pose_similarity = centered if args.pose_metric == "centered" else raw


    # Convert embedding similarity into a score between 0 and 100.
    semantic = 100 * np.clip(pose_similarity, 0, 1)

    # Average individual joint rotation and bone direction grades for each frame.
    ag = grade(ae).mean(axis=1)
    bg = grade(be).mean(axis=1)

    # Calculate the weighted similarity score for each frame.
    # 35% pose embeddings, 35% joint rotations, 30% bone directions.
    total = 0.35 * semantic + 0.35 * ag + 0.30 * bg


    # Define the columns for frame-by-frame evaluation results.
    fields = [
        "teacher_frame", "student_frame", "pose_cosine", "centered_cosine",
        "angle_error_deg", "bone_error_deg", "pose_score", "angle_score",
        "bone_score", "total"
    ]

    # Combine frame indices, angular errors, and similarity scores.
    rows = np.column_stack([
        i, k, raw, centered, ae.mean(axis=1), be.mean(axis=1),
        semantic, ag, bg, total
    ])

    # Load the teacher and student videos and retrieve their frame rates.
    caps = [cv2.VideoCapture(video) for video in videos]
    fps = [cap.get(cv2.CAP_PROP_FPS) for cap in caps]

    # Ensure both videos have matching frame rates for frame-by-frame comparison.
    if min(fps) <= 0 or abs(fps[0] - fps[1]) > 0.01:
        raise ValueError("Provide readable videos with matching FPS (GVHMR normally uses 30fps)")

    # Check both motion tracks before writing the scores and SMPL-X inputs.
    motions = []
    for data, cap, video, rate in zip([t, s], caps, videos, fps):
        size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        motions.append(export_motion(data, video, rate, size, count))

    # Keep the full motion and clean RGB clips alongside the matched scores.
    save_bundle(out, ["teacher", "student"], motions, videos)

    # Save frame-by-frame evaluation results.
    np.savetxt(out / "frame_scores.csv", rows, delimiter=",", header=",".join(fields), comments="")


    # The angle fields now store 21 local rotation errors in NAMES[1:] order.
    # Save joint positions and individual errors for further analysis and GauHuman visualization.
    np.savez_compressed(
        out / "details.npz",
        teacher_joints=world[0],
        student_joints=world[1],
        teacher_xy=xy[0],
        student_xy=xy[1],
        angle_errors=ae,
        bone_errors=be,
        teacher_source_frames=i + t.get("source_start", 0),
        student_source_frames=k + s.get("source_start", 0),
        teacher_frames=i,
        student_frames=k,
        bone_names=NAMES[1:],
        angle_names=NAMES[1:]
    )


    # Calculate average evaluation metrics across all matched frames.
    summary = {
        name: float(rows[:, idx].mean())
        for idx, name in enumerate(fields) if idx >= 2
    }

    # Store additional information about the evaluation configuration.
    summary["angle_metric"] = "local_rotation_geodesic_deg"
    summary["root_reference"] = "first_matched_heading"
    summary["model"] = t.get("hand_source", "GVHMR")
    summary["matched_frames"] = len(i)
    summary["offset_frames"] = args.offset
    summary["pose_metric"] = args.pose_metric
    summary["center_reference"] = "teacher_full_sequence"
    summary["centered_fallback_frames"] = int((~valid).sum().item())

    # Save and display the overall evaluation results.
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


    print("[6/6] Rendering comparison video...", flush=True)

    # Seek to the first aligned frame of each video.
    for cap, start in zip(caps, [i[0], k[0]]):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start))

    # Resize both videos to a common height while preserving their aspect ratios.
    h = 720

    # Round widths to even numbers for video encoding.
    widths = [
        int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH) * h /
                  cap.get(cv2.CAP_PROP_FRAME_HEIGHT) / 2) * 2)
        for cap in caps
    ]

    # Initialize the video writer for the side-by-side comparison.
    writer = cv2.VideoWriter(
        str(out / "comparison.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
        fps[0], (sum(widths), h)
    )

    if not writer.isOpened():
        raise RuntimeError("Cannot open video writer")

    try:
        # Iterate through corresponding teacher and student frames.
        for z, (u, v) in enumerate(zip(i, k)):

            frames = [cap.read() for cap in caps]

            if not all(ok for ok, _ in frames):
                raise RuntimeError("Video ended before matching results; use GVHMR processed videos")

            panels = []

            for n, (_, frame) in enumerate(frames):

                # Retrieve projected joint coordinates for the current frame.
                frame_index = [u, v][n]
                frame_joints = xy[n][frame_index]

                # Highlight bone direction errors on the student's skeleton.
                frame_errors = None if n == 0 else be[z]

                # Keep the error markers visible above the mesh.
                draw_mesh(frame, vertices[n][frame_index], model.faces, motions[n]["K"][frame_index])
                overlay(frame, frame_joints, frame_errors)

                # Resize the annotated frame.
                frame = cv2.resize(frame, (widths[n], h))

                # Display the teacher label or the student's current similarity score.
                label = "TEACHER" if n == 0 else f"STUDENT  {total[z]:.1f}/100"

                cv2.putText(frame, label, (15, 35), cv2.FONT_HERSHEY_SIMPLEX,
                            0.8, (255, 255, 255), 2)

                panels.append(frame)

            # Combine the teacher and student frames horizontally.
            comparison_frame = np.concatenate(panels, axis=1)

            writer.write(comparison_frame)

    finally:
        # Release video resources after rendering.
        writer.release()

        for cap in caps:
            cap.release()

    print(f"Results saved to {out}", flush=True)


if __name__ == "__main__":
    main()
