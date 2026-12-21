"""GauHuman data loader for our single-camera videos (copied into GauHuman/scene/ by setup_gauhuman.py).

Reads the frames and masks from prepare_gvhmr.py / sam2_masks.py and GVHMR's SMPL-X fit for each frame
(gvhmr_smplx.npz), and returns them in the format of GauHuman's own loaders. Adapted from its
DNA-Rendering (SMPL-X) loader; train with --smpl_type smplx.
"""
import os

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image

from scene.dataset_readers import (CameraInfo, SceneInfo, SMPLX, fetchPly, get_bound_2d_mask,
                                   getNerfppNorm, storePly)
from utils.graphics_utils import focal2fov
from utils.sh_utils import SH2RGB

# GVHMR fits the body only: hands, face and expression stay neutral.
ZERO_PARTS = {"jaw_pose": 3, "leye_pose": 3, "reye_pose": 3,
              "left_hand_pose": 45, "right_hand_pose": 45, "expression": 10}


# Load the neutral SMPL-X body model from GauHuman's assets.
def smplx_model():
    return SMPLX('assets/models/smplx/', smpl_type='smplx', gender='neutral', use_face_contour=True,
                 flat_hand_mean=False, use_pca=False, num_pca_comps=24, num_betas=10,
                 num_expression_coeffs=10, ext='npz')


# Pack one frame's SMPL-X parameters as (1, n) float32 arrays, with the hands, face and expression at zero.
def smplx_params(global_orient, body_pose, betas, transl):
    p = {"global_orient": global_orient, "body_pose": body_pose, "betas": betas, "transl": transl}
    p = {k: np.asarray(v, np.float32).reshape(1, -1) for k, v in p.items()}
    p.update({k: np.zeros((1, n), np.float32) for k, n in ZERO_PARTS.items()})
    return p


# Pose the body, and add the keys GauHuman expects to p (poses, shapes, R, Th).
# returns the vertices and their bounds, 5 cm larger on each side
def run_smplx(model, p):
    out = model(**{k: torch.from_numpy(v) for k, v in p.items()}, return_full_pose=True)
    p["poses"] = out.full_pose.detach()
    p["shapes"] = np.concatenate([p["betas"], p["expression"]], axis=-1)
    p["R"] = np.eye(3).astype(np.float32)
    p["Th"] = p["transl"].astype(np.float32)
    xyz = out.vertices.detach().numpy().reshape(-1, 3).astype(np.float32)
    return xyz, np.stack([xyz.min(0) - 0.05, xyz.max(0) + 0.05])


# Build GauHuman's canonical 'big pose' (legs apart), as in its DNA-Rendering loader.
# returns its parameters, vertices and bounds
def big_pose(model):
    # Turn the hips 45 degrees apart and the ankles 30 degrees the other way.
    body = np.zeros((1, 63), np.float32)
    body[0, 2], body[0, 5] = 45 / 180 * np.pi, -45 / 180 * np.pi
    body[0, 20], body[0, 23] = -30 / 180 * np.pi, 30 / 180 * np.pi
    p = smplx_params(np.zeros(3), body, np.zeros(10), np.zeros(3))
    return (p, *run_smplx(model, p))


# Build GauHuman's CameraInfo for video frame fid: GVHMR's fixed camera (identity extrinsics, intrinsics K)
# and body fit.
# image = RGB floats in [0, 1] at full video size; msk = person mask of the same size
def frame_camera(d, model, big, fid, uid, image, msk, image_path=""):
    # Shrink the image, the mask and the intrinsics to the training scale.
    scale, K = float(d["scale"]), d["K"].astype(np.float32).copy()
    if scale != 1:
        size = (int(image.shape[1] * scale), int(image.shape[0] * scale))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        msk = cv2.resize(msk, size, interpolation=cv2.INTER_NEAREST)
        K[:2] *= scale
    image = Image.fromarray(np.clip(image * 255, 0, 255).astype(np.uint8))

    # Keep the camera at the origin, since GVHMR's fits are in camera coordinates.
    w2c = np.eye(4)

    # Pose the body with GVHMR's fit, and find the image area its bounds cover.
    p = smplx_params(d["global_orient"][fid], d["body_pose"][fid], d["betas"][fid], d["transl"][fid])
    # FlowHMR supplies both hands as 15 local rotations relative to the SMPL-X mean.
    for key in ("left_hand_pose", "right_hand_pose"):
        if key in d:
            p[key] = d[key][fid].reshape(1, 45).astype(np.float32)
    xyz, bound = run_smplx(model, p)
    bound_mask = get_bound_2d_mask(bound, K, w2c[:3], image.size[1], image.size[0])
    bp, bp_xyz, bp_bound = big
    return CameraInfo(
        uid=uid, pose_id=int(fid), R=w2c[:3, :3].T, T=w2c[:3, 3], K=K,
        FovY=focal2fov(K[1, 1], image.size[1]), FovX=focal2fov(K[0, 0], image.size[0]),
        image=image, image_path=image_path, image_name=f"{fid:06d}",
        bkgd_mask=Image.fromarray(np.clip(msk * 255, 0, 255).astype(np.uint8)),
        bound_mask=Image.fromarray(np.clip(bound_mask * 255, 0, 255).astype(np.uint8)),
        width=image.size[0], height=image.size[1], smpl_param=p, world_vertex=xyz, world_bound=bound,
        big_pose_smpl_param=bp, big_pose_world_vertex=bp_xyz, big_pose_world_bound=bp_bound)


# Build CameraInfos for prepared frames, with the background removed by the mask.
def read_cameras(path, frame_ids, white_background):
    d = np.load(os.path.join(path, "gvhmr_smplx.npz"))
    model = smplx_model()
    big = big_pose(model)
    cams = []
    for uid, fid in enumerate(map(int, frame_ids)):
        # Read the frame and its mask, and paint the background white or black.
        image_path = os.path.join(path, "images", f"{fid:06d}.jpg")
        image = imageio.imread(image_path).astype(np.float32)[..., :3] / 255
        msk = (imageio.imread(os.path.join(path, "mask", f"{fid:06d}.png")) > 127).astype(np.float32)
        msk = msk[..., 0] if msk.ndim == 3 else msk
        image[msk == 0] = 1 if white_background else 0
        cams.append(frame_camera(d, model, big, fid, uid, image, msk, image_path))
    return cams


# Load the training and test frames in the format GauHuman's Scene expects.
# GauHuman's scene/__init__.py calls this for data paths containing 'gvhmr' (setup_gauhuman.py adds the call).
def readGVHMRInfo(path, white_background, output_path, eval):
    # Read the training and test frames. Without --eval, train on the test frames too.
    d = np.load(os.path.join(path, "gvhmr_smplx.npz"))
    train_cams = read_cameras(path, d["train_ids"], white_background)
    test_cams = read_cameras(path, d["test_ids"], white_background)
    if not eval:
        train_cams, test_cams = train_cams + test_cams, []
    print(f"{len(train_cams)} training and {len(test_cams)} test frames")

    norm = getNerfppNorm(train_cams)
    norm['radius'] = 1  # one camera, as in GauHuman's other single-view setups

    # Start the Gaussians on the big-pose body with random colors, unless a starting point cloud exists.
    ply_path = os.path.join('output', output_path, "points3d.ply")
    if not os.path.exists(ply_path):
        os.makedirs(os.path.dirname(ply_path), exist_ok=True)
        xyz = train_cams[0].big_pose_world_vertex
        storePly(ply_path, xyz, SH2RGB(np.random.random((len(xyz), 3)) / 255) * 255)
    return SceneInfo(point_cloud=fetchPly(ply_path), train_cameras=train_cams, test_cameras=test_cams,
                     nerf_normalization=norm, ply_path=ply_path)
