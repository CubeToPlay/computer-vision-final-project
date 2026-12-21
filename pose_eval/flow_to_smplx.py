"""Map FlowHMR SMPL-H motion to SMPL-X and fit a static camera for the overlay."""
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import smplx
import torch
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def keypoints(root, video, boxes, cache):
    # Use only the 2D ViTPose detector. No GVHMR 3D predictions enter this fit.
    if cache.exists():
        return np.load(cache)
    previous = Path.cwd()
    sys.path.insert(0, str(root))
    try:
        os.chdir(root)
        from hmr4d.utils.preproc import VitPoseExtractor
        from hmr4d.utils.geo.hmr_cam import get_bbx_xys_from_xyxy
        crops = get_bbx_xys_from_xyxy(torch.tensor(boxes).float(), base_enlarge=1.2)
        points = VitPoseExtractor().extract(str(video), crops).cpu().numpy()
    finally:
        os.chdir(previous)
        sys.path.pop(0)
    np.save(cache, points)
    return points


def fit_camera(joints, points, K):
    # Fit a single rigid world-to-camera transform for a tripod shot.
    # Hold out both wrists so their reprojection error remains useful for validation.
    xyz = joints[:, [16, 17, 18, 19, 1, 2, 4, 5, 7, 8]]
    obs = points[:, [5, 6, 7, 8, 11, 12, 13, 14, 15, 16]]
    valid = (obs[..., 2] > .35) & np.isfinite(obs).all(-1)
    if valid.sum() < 8:
        raise ValueError("Insufficient 2D keypoints to align the FlowHMR mesh")
    def residual(x):
        cam = xyz @ Rotation.from_rotvec(x[:3]).as_matrix().T + x[3:]
        uv = cam @ K.transpose(0, 2, 1)
        return ((uv[..., :2] / np.maximum(uv[..., 2:], .05) - obs[..., :2])[valid]).ravel()

    # SMPL-X is Y-up. OpenCV uses positive depth and a downward image Y axis.
    guess = np.array([np.pi, 0., 0., 0., 1., 4.])
    fit = least_squares(residual, guess, loss="soft_l1", f_scale=20, max_nfev=100)
    R = Rotation.from_rotvec(fit.x[:3])
    shift = fit.x[3:]
    err = np.linalg.norm(residual(fit.x).reshape(-1, 2), axis=1)
    if not fit.success or np.median(err) > .1 * np.median(K[:, 0, 0]):
        raise ValueError("Static camera fit failed. Check the recording and track.")
    print(f"Static camera median reprojection error: {np.median(err):.1f} px", flush=True)
    return R, shift, float(np.median(err))


def convert(folder, name, assets):
    src = folder / name
    z = np.load(src / "flowhmr_latest.npz", allow_pickle=False)
    cam = np.load(src / f"{name}_static_camera.npz", allow_pickle=False)
    track = np.load(src / f"{name}_bbox.npz", allow_pickle=False)
    a = z["poses"].reshape(-1, 52, 3)
    n = len(a)
    start, end = map(int, track["start_end"])
    video = src / f"{name}_30fps.mp4"
    cap = cv2.VideoCapture(str(video))
    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if n < 1 or n != end-start+1 or length <= end or not np.isclose(z["mocap_framerate"], 30):
        raise ValueError(f"{name}: inconsistent track, frame count or rate")
    K = cam["K"]
    if K.shape != (n, 3, 3) or not np.isfinite(K).all():
        raise ValueError("Invalid FlowHMR camera intrinsics")
    if not np.isfinite(a).all() or not np.isfinite(z["trans"]).all():
        raise ValueError("Non-finite FlowHMR motion")

    # Preserve the source pelvis trajectory. SMPL-H and SMPL-X shape bases differ.
    h = np.load(assets / "FlowHMR/assets/body_models/smplh/neutral/model.npz")
    b = np.atleast_2d(z["betas"])
    reg = h["J_regressor"][0]
    pelvis = reg @ h["v_template"] + np.einsum("v,vck,nk->nc", reg, h["shapedirs"][:, :, :b.shape[1]], b)
    pelvis = pelvis + z["trans"]
    model = smplx.create(str(assets / "GVHMR/inputs/checkpoints/body_models"),
                         model_type="smplx", gender="neutral", ext="npz",
                         use_pca=False, flat_hand_mean=False)
    rest = (model.J_regressor[:22] @ model.v_template).detach().numpy()
    # Compute world joints by forward kinematics for the camera fit.
    R = Rotation.from_rotvec(a[:, :22].reshape(-1, 3)).as_matrix().reshape(n, 22, 3, 3)
    joints = np.zeros((n, 22, 3))
    joints[:, 0] = pelvis
    for child in range(1, 22):
        parent = int(model.parents[child])
        joints[:, child] = joints[:, parent] + R[:, parent] @ (rest[child] - rest[parent])
        R[:, child] = R[:, parent] @ R[:, child]

    boxes = np.pad(track["bbox"], ((start, length-end-1), (0, 0)), mode="edge")
    points = keypoints(assets / "GVHMR", video, boxes, folder / "keypoints.npy")[start:end+1]
    rotation, shift, error = fit_camera(joints, points, K)
    # Subtract the default hand mean once. The SMPL-X layer adds it back.
    hands = a[:, 22:].reshape(n, 90) - model.pose_mean.detach().numpy().reshape(-1)[-90:]
    def tensor(x):
        return torch.tensor(x, dtype=torch.float32)
    world = dict(global_orient=tensor(a[:, 0]), body_pose=tensor(a[:, 1:22].reshape(n, 63)),
                 left_hand_pose=tensor(hands[:, :45]), right_hand_pose=tensor(hands[:, 45:]),
                 betas=torch.zeros(n, 10), transl=tensor(pelvis - rest[0]))
    camera = dict(world)
    camera["global_orient"] = tensor((rotation * Rotation.from_rotvec(a[:, 0])).as_rotvec())
    camera["transl"] = tensor(rotation.apply(pelvis) + shift - rest[0])
    result = dict(smpl_params_global=world, smpl_params_incam=camera, K_fullimg=tensor(K),
                  source_start=start, hand_source="FlowHMR", camera_fit_px=error,
                  world_to_camera_R=tensor(rotation.as_matrix()), world_to_camera_t=tensor(shift))
    torch.save(result, folder / "converted.pt")
    return start, end, length


if __name__ == "__main__":
    import subprocess
    folder, name = Path(sys.argv[1]).resolve(), sys.argv[2]
    start, end, length = convert(folder, name, Path(__file__).resolve().parent)
    if start or end + 1 != length:
        # Match the exact inclusive track range, retaining source_start in the motion.
        video = folder / name / f"{name}_30fps.mp4"
        trimmed = video.with_name("tracked.mp4")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(video), "-vf",
                        f"trim=start_frame={start}:end_frame={end+1},setpts=PTS-STARTPTS",
                        "-an", "-c:v", "libx264", str(trimmed)], check=True)
        trimmed.replace(video)
