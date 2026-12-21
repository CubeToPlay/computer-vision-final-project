"""Export GVHMR body motion and read one frame for GauHuman's SMPL-X path."""
from pathlib import Path
import shutil
import numpy as np


def get_SMPLx(data, frame, space="global"):
    # Match the fullpose format used by the GauHuman SMC reader.
    if space not in ("global", "incam"):
        raise ValueError(space)
    if not 0 <= frame < len(data["body_pose"]):
        raise IndexError(frame)
    return {
        "fullpose": data[space + "_fullpose"][frame].copy(),
        "transl": data[space + "_transl"][frame].copy(),
        "betas": data[space + "_betas"][frame].copy(),
        "expression": data["expression"][frame].copy()
    }


def params(data, frame, space="global"):
    # Split the 55 input rotations into SMPL-X keyword arguments.
    p = get_SMPLx(data, frame, space)
    a = p.pop("fullpose")
    p.update(global_orient=a[0], body_pose=a[1:22], jaw_pose=a[22], leye_pose=a[23],
             reye_pose=a[24], left_hand_pose=a[25:40], right_hand_pose=a[40:55])
    return {key: value.reshape(1, -1) for key, value in p.items()}


def export_motion(data, video, fps, size, count):
    # Preserve the original frame order so the grading indices map back to the video.
    n = len(data["smpl_params_global"]["body_pose"])
    if count != n:
        raise ValueError(f"{video} has {count} frames but the motion has {n}. Use 0_input_video.mp4.")

    def frames(tensor, width):
        values = tensor.detach().cpu().numpy().reshape(-1, width)
        if not np.isfinite(values).all() or len(values) not in (1, n):
            raise ValueError("Invalid SMPL-X or camera parameters")
        return np.broadcast_to(values, (n, width)).astype(np.float32)

    motion = dict(K=frames(data["K_fullimg"], 9).reshape(n, 3, 3), fps=fps,
                  image_size_wh=np.array(size), expression=np.zeros((n, 10), "f"),
                  hand_source=data.get("hand_source", "default"), source_start=data.get("source_start", 0))
    if "camera_fit_px" in data:
        motion["camera_fit_px"] = data["camera_fit_px"]
        for key in ("world_to_camera_R", "world_to_camera_t"):
            motion[key] = data[key].numpy()

    for space in ("global", "incam"):
        p = data["smpl_params_" + space]
        pose = np.zeros((n, 55, 3), "f")
        pose[:, 0] = frames(p["global_orient"], 3)
        pose[:, 1:22] = frames(p["body_pose"], 63).reshape(n, 21, 3)
        for side, start in (("left", 25), ("right", 40)):
            key = side + "_hand_pose"
            if key in p:
                pose[:, start:start+15] = frames(p[key], 45).reshape(n, 15, 3)
        motion[space + "_fullpose"] = pose
        motion[space + "_transl"] = frames(p["transl"], 3)
        motion[space + "_betas"] = frames(p["betas"], 10)

    pose = motion["global_fullpose"]
    motion["body_pose"] = pose[:, 1:22].reshape(n, 63)
    motion["left_hand_pose"] = pose[:, 25:40].reshape(n, 45)
    motion["right_hand_pose"] = pose[:, 40:55].reshape(n, 45)
    return motion


def save_bundle(out, names, motions, videos):
    for name, motion, video in zip(names, motions, videos):
        np.savez_compressed(out / f"{name}_smplx.npz", **motion)
        target = out / (name + "_rgb" + Path(video).suffix)
        if Path(video).resolve() != target.resolve():
            shutil.copyfile(video, target)
    reader = Path(__file__).resolve()
    if reader != (out / reader.name).resolve():
        shutil.copyfile(reader, out / reader.name)
    (out / "GAUHUMAN.md").write_text(GUIDE)


GUIDE = """# Motion and grading results

Start with comparison.mp4. Use the clean teacher_rgb and student_rgb clips for image inputs.
The comparison video is resized and annotated. Its frame numbers index matched pairs.

From this folder, read one student frame with NumPy.

```python
import numpy as np
from gauhuman_io import get_SMPLx, params

motion = dict(np.load("student_smplx.npz", allow_pickle=False))
errors = np.load("details.npz", allow_pickle=False)
pair = 0
frame = int(errors["student_frames"][pair])
smpl_dict = get_SMPLx(motion, frame, "incam")
kwargs = params(motion, frame, "incam")
K = motion["K"][frame]
degrees = dict(zip(errors["angle_names"], errors["angle_errors"][pair]))
```

Use get_SMPLx in place of the SMC motion lookup in a custom reader. For direct SMPL-X calls,
convert kwargs to tensors on the model device. Use neutral SMPL-X with use_pca=False,
flat_hand_mean=False, 10 betas and 10 expression coefficients. Each fullpose is 55 by 3
in axis-angle radians. Wrist joints are 20 and 21. Hands occupy 25:40 and 40:55.
Use the model's returned full_pose for skinning. Never add the hand mean twice.

For original-image projection use incam with identity camera extrinsics and K in pixels.
For another camera use global with the corresponding calibrated world-to-camera transform.
The files contain estimated intrinsics, frame rate and image_size_wh. No measured extrinsics
are supplied. Translation is in meters. The global and incam tracks cover the full clips.

hand_source identifies default GVHMR fingers or estimated FlowHMR fingers.
FlowHMR uses neutral shape and an estimated static camera fit for projection.
source_start gives the original 30 fps frame index of the first exported pose.
The grader scores wrists but excludes finger articulation. Angle and bone errors have 21
columns in SMPL-X order starting at joint 1. Bone names refer to the child joint.
Match each error row to teacher_frames and student_frames before highlighting.

This is motion input for an SMPL-X avatar. Rendering still requires a compatible trained
avatar and licensed body model. Training from video also needs masks and camera setup.
"""
