"""Render the trained avatar with the grader's errors highlighted: red where a body part is over 20 deg off.

Run from the GauHuman checkout (run_gauhuman.py does this):
    python ../render_errors.py -m output/gvhmr/<name> --grade-dir <grader results> \
        --video <GVHMR output>/0_input_video.mp4 --out errors.mp4

For every frame pair the grader matched, the avatar is posed with GVHMR's fit for that student frame,
and each Gaussian is tinted by the errors of the joints it moves with. Output: [video frame | avatar].
"""
import os
import sys
from argparse import ArgumentParser

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# Load GauHuman's modules from the GauHuman checkout this runs in.
sys.path.insert(0, os.getcwd())
from arguments import ModelParams, PipelineParams, get_combined_args  # noqa: E402
from gaussian_renderer import render  # noqa: E402
from scene import Scene  # noqa: E402
from scene.gaussian_model import GaussianModel  # noqa: E402
from scene.gvhmr_reader import big_pose, frame_camera, smplx_model  # noqa: E402
from utils.camera_utils import loadCam  # noqa: E402
from utils.sh_utils import eval_sh  # noqa: E402

from error_colors import RED_OVER, joint_tints, load_errors  # noqa: E402


# Work out how strongly each Gaussian moves with each SMPL-X joint, the way GauHuman's renderer does:
# the weights of the nearest SMPL-X vertex, refined by GauHuman's learned offset network.
# returns (N, 55) skinning weights
def skinning_weights(gaussians, big_pose_vertices):
    xyz = gaussians.get_xyz
    _, ids = gaussians.knn(big_pose_vertices[None].float(), xyz[None].float())
    weights = gaussians.SMPL_NEUTRAL['weights'][ids].view(len(xyz), -1)
    offset = gaussians.lweight_offset_decoder(xyz[None].detach()).permute(0, 2, 1)[0]
    return F.softmax(torch.log(weights + 1e-9) + offset, dim=-1)


# Tint each Gaussian by the errors of the joints it moves with, in proportion to its skinning weights.
# returns (N, 1) how strongly each Gaussian is tinted and (N, 3) its tint color, already times that
def gaussian_tints(weights, bone_errors):
    rgb_j, alpha_j = (torch.from_numpy(x).to(weights.device) for x in joint_tints(bone_errors))
    return weights @ alpha_j[:, None], weights @ (rgb_j * alpha_j[:, None])


# Render the avatar with each Gaussian's color mixed toward its tint.
# alpha = how much, tint = color * alpha
# returns GauHuman's render() output for the tinted avatar
def render_tinted(cam, gaussians, pipe, bg, alpha, tint):
    # Render once to get the pose, then work out each Gaussian's trained color from this view.
    plain = render(cam, gaussians, pipe, bg, return_smpl_rot=True)
    T, t = plain["transforms"], plain["translation"]
    posed = (torch.matmul(T, gaussians.get_xyz[..., None]).squeeze(-1) + t).reshape(-1, 3)
    shs = gaussians.get_features.transpose(1, 2).view(len(posed), 3, -1)
    dirs = F.normalize(posed - cam.camera_center, dim=1)
    color = torch.clamp_min(eval_sh(gaussians.active_sh_degree, shs, dirs) + 0.5, 0.0)

    # Render again with the tinted colors.
    return render(cam, gaussians, pipe, bg, override_color=(1 - alpha) * color + tint, transforms=T, translation=t)


# Render each matched student frame next to the avatar tinted by its errors, and save the video.
@torch.no_grad()
def main():
    parser = ArgumentParser(description=__doc__)
    model, pipeline = ModelParams(parser, sentinel=True), PipelineParams(parser)
    parser.add_argument("--iteration", type=int, default=-1)
    parser.add_argument("--grade-dir", required=True, help="grader results with details.npz")
    parser.add_argument("--video", required=True, help="the student's GVHMR 0_input_video.mp4")
    parser.add_argument("--out", required=True)
    args = get_combined_args(parser)
    dataset, pipe = model.extract(args), pipeline.extract(args)

    # Load the grader's errors and the student's GVHMR fits.
    frames, errors = load_errors(os.path.join(args.grade_dir, "details.npz"))
    if np.any(np.diff(frames) != 1):
        raise ValueError("Expected consecutive student frames (the grader uses a fixed offset).")
    fits = np.load(os.path.join(dataset.source_path, "gvhmr_smplx.npz"))
    body = smplx_model()
    big = big_pose(body)

    # Load the trained avatar and work out which joints each Gaussian moves with.
    gaussians = GaussianModel(dataset.sh_degree, dataset.smpl_type, dataset.motion_offset_flag, dataset.actor_gender)
    Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
    bg = torch.tensor([1., 1, 1] if dataset.white_background else [0., 0, 0], device="cuda")
    weights = skinning_weights(gaussians, torch.tensor(big[1], device="cuda"))

    # Start reading the video at the first matched frame.
    cap = cv2.VideoCapture(args.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frames[0]))
    writer = None
    for pair, fid in enumerate(frames):
        # Pose the avatar with GVHMR's fit for this student frame.
        ok, bgr = cap.read()
        if not ok:
            raise RuntimeError(f"Could not read frame {fid} of {args.video}")
        rgb = bgr[..., ::-1].astype(np.float32) / 255
        cam = loadCam(dataset, pair, frame_camera(fits, body, big, int(fid), pair, rgb, np.ones(rgb.shape[:2])), 1.0)

        # Render the avatar tinted by this pair's errors, clear everything outside the body's bounds as
        # GauHuman's render.py does, and convert it to an 8-bit BGR image for OpenCV.
        image = render_tinted(cam, gaussians, pipe, bg, *gaussian_tints(weights, errors[pair]))["render"]
        image.permute(1, 2, 0)[cam.bound_mask[0] == 0] = bg
        avatar = (image.clamp(0, 1).permute(1, 2, 0).cpu().numpy()[..., ::-1] * 255).astype(np.uint8)

        # Put the video frame next to the avatar, label it, and add it to the video.
        panel = np.hstack([cv2.resize(bgr, avatar.shape[1::-1]), avatar])
        cv2.putText(panel, f"frame {fid}   red: over {RED_OVER} deg off", (12, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        if writer is None:
            writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), cap.get(cv2.CAP_PROP_FPS),
                                     panel.shape[1::-1])
        writer.write(panel)
    writer.release()
    print("Saved", args.out)


if __name__ == "__main__":
    main()
