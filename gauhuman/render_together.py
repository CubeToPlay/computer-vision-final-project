"""Render two trained GauHuman avatars side by side in one scene, each dancing its own motion.

Each dancer's motion comes from their GVHMR results. 
Run from the GauHuman checkout (run_together.py does this):
  python ../render_together.py --left output/gvhmr/<teacher> --right output/gvhmr/<student> \
      --left_gvhmr <teacher GVHMR folder> --right_gvhmr <student GVHMR folder> --iteration 1200 --out <folder>
--offset pairs left frame i with right frame i + offset, as the grader does (run_together.py reads it
from the grader's results); 0 means both videos start at the same moment.
--grade_dir tints the right dancer (the student) by the grader's errors, as render_errors.py does:
red where a body part is over 20 deg off.
Writes side_by_side.mp4, preview.gif and still.jpg to --out.
"""
import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile
from argparse import Namespace
from types import SimpleNamespace

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

from prepare_flowhmr import read_motion


# Load GVHMR's gravity-aligned world fits for every video frame, and the video's frame rate (30 if unknown).
def load_motion(gvhmr_dir):
    if gvhmr_dir.endswith(".npz"):
        motion = np.load(gvhmr_dir, allow_pickle=False)
        return read_motion(motion, "global"), float(motion["fps"])
    res = torch.load(os.path.join(gvhmr_dir, "hmr4d_results.pt"), map_location="cpu", weights_only=True)
    params = {k: v.numpy().astype(np.float32) for k, v in res["smpl_params_global"].items()}
    fps = cv2.VideoCapture(os.path.join(gvhmr_dir, "0_input_video.mp4")).get(cv2.CAP_PROP_FPS)
    return params, (fps if fps and fps > 1 else 30.0)


# Match a left frame and a right frame to each output frame. The right frame is offset frames later,
# as in the grader (0: both videos start at the same moment).
# returns the left and right frame numbers, up to where either video runs out (or after seconds, if given)
def frame_pairs(n_left, fps_left, n_right, fps_right, fps_out, start=0.0, seconds=-1.0, offset=0):
    # Find each video's frame nearest to each output time.
    t = np.arange(start, n_left / fps_left + 1.0, 1.0 / fps_out)
    left = np.round(t * fps_left).astype(int)
    right = np.round(t * fps_right).astype(int) + offset

    # Keep the times both videos cover, from the first one up to the first gap.
    ok = (left >= 0) & (left < n_left) & (right >= 0) & (right < n_right)
    if seconds > 0:
        ok &= t < start + seconds
    first = np.argmax(ok)
    ok[:first] = False
    stop = first + np.argmin(ok[first:]) if not ok[first:].all() else len(ok)
    return left[first:stop], right[first:stop]


# Make the rotation that turns the dancer's up direction to +y, and their facing during the first second to +z.
def facing_turn(global_orient, fps):
    R = Rotation.from_rotvec(global_orient).as_matrix()
    up = R[:, :, 1].mean(0)                          # the body's own up axis, averaged over the clip
    up /= np.linalg.norm(up)
    fwd = R[:max(1, int(round(fps)))].mean(0)[:, 2]  # the body's forward axis during the first second

    # Make the forward axis horizontal.
    fwd = fwd - fwd.dot(up) * up
    fwd /= np.linalg.norm(fwd)
    return np.stack([np.cross(up, fwd), up, fwd])    # rows: new x, y (up), z (toward the camera)


# Find the offset that puts the centre of the dancer's body at the start at x = z = 0, and their lowest point
# on the floor (y = 0).
# posed_points = (frames, points, 3) body points without GVHMR's translation (what GauHuman calls posed)
# returns the offset and the placed points: placed = turn @ (posed + transl) + offset
def place(turn, transl, posed_points):
    world = (posed_points + transl[:, None]) @ turn.T
    start = world[0].mean(0)
    offset = np.array([-start[0], -world[..., 1].min(), -start[2]], np.float32)
    return offset, world + offset


# Build a GauHuman camera at eye looking at target, with OpenCV axes (x right, y down, z forward).
# returns R (camera-to-world rotation) and T (world-to-camera translation)
def look_at(eye, target, up):
    z = target - eye
    z /= np.linalg.norm(z)
    y = -(up - up.dot(z) * z)
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    c2w = np.stack([x, y, z], axis=1)
    return c2w, -c2w.T @ eye


# Place a camera in front of the scene (+z side), slightly above, far enough back to keep every point in view.
def fit_camera(points, width, height, focal, elevation_deg=8.0, margin=1.12):
    # Find the box around all the points, with a margin.
    lo, hi = points.min(0), points.max(0)
    center = (lo + hi) / 2
    half_w, half_h = (hi[0] - lo[0]) / 2 * margin, (hi[1] - lo[1]) / 2 * margin

    # Move back until both the width and the height fit, plus half the scene's depth.
    dist = max(half_w * focal / (width / 2), half_h * focal / (height / 2)) + (hi[2] - lo[2]) / 2
    e = math.radians(elevation_deg)
    eye = center + dist * np.array([0.0, math.sin(e), math.cos(e)])
    return look_at(eye, center, np.array([0.0, 1.0, 0.0]))


# Find the pixel positions of world points for a GauHuman-style camera (used for the labels and in tests).
def project(points, R, T, K):
    cam = points @ R + T # world -> camera: R is camera-to-world
    uv = cam @ K.T
    return uv[:, :2] / uv[:, 2:]


# Combine two renders drawn on black: per pixel, the nearer avatar goes in front of the other.
# layers = two (rgb [3,H,W], alpha [1,H,W], depth [1,H,W]) tensors from GauHuman's render()
def composite(layers, background):
    # Find each pixel's depth; empty pixels are infinitely far away.
    (rgb1, a1, d1), (rgb2, a2, d2) = layers
    inf = torch.tensor(float("inf"), device=rgb1.device)
    z1 = torch.where(a1 > 1e-3, d1 / a1.clamp_min(1e-6), inf)
    z2 = torch.where(a2 > 1e-3, d2 / a2.clamp_min(1e-6), inf)

    # Lay the nearer avatar over the farther one, then both over the background.
    first = z1 <= z2
    front_rgb, front_a = torch.where(first, rgb1, rgb2), torch.where(first, a1, a2)
    back_rgb, back_a = torch.where(first, rgb2, rgb1), torch.where(first, a2, a1)
    rgb = front_rgb + (1 - front_a) * back_rgb
    alpha = front_a + (1 - front_a) * back_a
    return (rgb + (1 - alpha) * background.view(3, 1, 1)).clamp(0, 1)


# Load a trained GauHuman avatar: its Gaussians and its two small pose networks.
def load_avatar(model_dir, iteration):
    from gaussian_renderer import GaussianModel

    # Read the settings it was trained with, which GauHuman saves as Python text.
    with open(os.path.join(model_dir, "cfg_args")) as f:
        cfg = eval(f.read(), {"Namespace": Namespace})

    # Load the Gaussians, and the pose networks if it was trained with them.
    g = GaussianModel(cfg.sh_degree, cfg.smpl_type, cfg.motion_offset_flag, cfg.actor_gender)
    g.load_ply(os.path.join(model_dir, "point_cloud", f"iteration_{iteration}", "point_cloud.ply"))
    if cfg.motion_offset_flag:
        ckpt = torch.load(os.path.join(model_dir, "mlp_ckpt", f"iteration_{iteration}", "ckpt.pth"),
                          map_location="cuda:0")
        g.pose_decoder.load_state_dict(ckpt["pose_decoder"])
        g.lweight_offset_decoder.load_state_dict(ckpt["lweight_offset_decoder"])
    return g


# Move SMPL-X parameters to the GPU as float tensors.
def to_cuda(params):
    return {k: (v if torch.is_tensor(v) else torch.as_tensor(np.asarray(v))).float().cuda() for k, v in params.items()}


# Render both avatars dancing side by side, and save side_by_side.mp4, preview.gif and still.jpg.
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--left", required=True, help="trained avatar folder (output/gvhmr/<name>) shown on the left")
    ap.add_argument("--right", required=True, help="trained avatar folder shown on the right")
    ap.add_argument("--left_gvhmr", required=True, help="GVHMR folder with the left dancer's motion")
    ap.add_argument("--right_gvhmr", required=True, help="GVHMR folder with the right dancer's motion")
    ap.add_argument("--iteration", type=int, required=True)
    ap.add_argument("--labels", default="Teacher,Student")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=0, help="output frame rate (0: the left video's)")
    ap.add_argument("--start", type=float, default=0.0, help="first second to render (left video's time)")
    ap.add_argument("--seconds", type=float, default=-1, help="how many seconds to render (-1: all)")
    ap.add_argument("--offset", type=int, default=0,
                    help="right frame minus left frame, as in the grader (0: both videos start together)")
    ap.add_argument("--grade_dir", help="grader results with details.npz: tint the right dancer by its errors")
    ap.add_argument("--gap", type=float, default=0.3, help="space between the two dancers, in metres")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    a = ap.parse_args()

    # Load GauHuman's modules from the GauHuman checkout this runs in.
    sys.path.insert(0, os.getcwd())
    from arguments import PipelineParams
    from gaussian_renderer import render
    from scene.gvhmr_reader import big_pose, hands, run_smplx, smplx_model, smplx_params
    from utils.graphics_utils import focal2fov, getProjectionMatrix_refine, getWorld2View2

    # Load both motions and match their frames.
    motions = [load_motion(a.left_gvhmr), load_motion(a.right_gvhmr)]
    fps_out = a.fps or motions[0][1]
    pairs = frame_pairs(len(motions[0][0]["transl"]), motions[0][1], len(motions[1][0]["transl"]), motions[1][1],
                        fps_out, a.start, a.seconds, a.offset)
    if len(pairs[0]) == 0:
        raise SystemExit("Nothing to render with this --start / --seconds / --offset.")
    print(f"Rendering {len(pairs[0])} frames ({len(pairs[0]) / fps_out:.1f} s at {fps_out:.0f} fps)")

    # Pose each dancer's body in every frame, turn them to face the camera and stand them on the floor.
    model = smplx_model()
    dancers = []
    for (p, fps), frames in zip(motions, pairs):
        params, posed = [], []
        for f in frames:                              # SMPL-X for each frame, without GVHMR's translation
            q = smplx_params(p["global_orient"][f], p["body_pose"][f], p["betas"][f], np.zeros(3), **hands(p, f))
            xyz, _ = run_smplx(model, q)
            params.append(q)
            posed.append(xyz)
        posed = np.stack(posed)
        turn = facing_turn(p["global_orient"][frames], fps_out)
        offset, placed = place(turn, p["transl"][frames], posed)
        dancers.append(dict(params=params, turn=turn, offset=offset, transl=p["transl"][frames], placed=placed))

    # Place them side by side: the left dancer's rightmost point and the right dancer's leftmost point gap apart.
    shifts = [-a.gap / 2 - dancers[0]["placed"][..., 0].max(), a.gap / 2 - dancers[1]["placed"][..., 0].min()]
    for d, s in zip(dancers, shifts):
        d["offset"] = d["offset"] + np.array([s, 0, 0], np.float32)
        d["placed"][..., 0] += s

    # Fit one camera that keeps both dancers in view the whole time.
    W, H = a.width, a.height
    K = np.array([[W, 0, W / 2], [0, W, H / 2], [0, 0, 1]], np.float32)   # about a 53-degree wide lens
    every = np.concatenate([d["placed"][::5].reshape(-1, 3) for d in dancers])
    R_cam, T_cam = fit_camera(every, W, H, K[0, 0])
    wvt = torch.tensor(getWorld2View2(R_cam, T_cam)).transpose(0, 1).cuda()
    proj = getProjectionMatrix_refine(torch.tensor(K).cuda(), H, W, 0.001, 1000).transpose(0, 1)
    full = wvt.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0)
    center = wvt.inverse()[3, :3]

    # Load both avatars, and GauHuman's default render settings, as in training.
    bp, bp_xyz, _ = big_pose(model)
    big_param, big_xyz = to_cuda(bp), torch.as_tensor(bp_xyz).float().cuda()
    avatars = [load_avatar(a.left, a.iteration), load_avatar(a.right, a.iteration)]
    defaults = argparse.ArgumentParser()
    pipe = PipelineParams(defaults).extract(defaults.parse_args([]))
    black = torch.zeros(3, device="cuda")
    labels = a.labels.split(",")

    # With grader results, find the right dancer's errors for each frame the grader paired, and which joints
    # each of its Gaussians moves with.
    errors = {}
    if a.grade_dir:
        from error_colors import RED_OVER, load_errors
        from render_errors import gaussian_tints, render_tinted, skinning_weights
        student_frames, bone_errors = load_errors(os.path.join(a.grade_dir, "details.npz"))
        errors = dict(zip(student_frames.tolist(), bone_errors))
        with torch.no_grad():
            weights = skinning_weights(avatars[1], big_xyz)

    tmp = tempfile.mkdtemp()
    os.makedirs(a.out, exist_ok=True)
    with torch.no_grad():
        for i in range(len(pairs[0])):
            # Render each dancer alone on black, the right one tinted by its errors if the grader paired this frame.
            layers = []
            student_frame = int(pairs[1][i])
            for side, (d, g) in enumerate(zip(dancers, avatars)):
                q = dict(d["params"][i])
                q["R"] = d["turn"]                                     # turn the whole body to face the camera
                q["Th"] = (d["turn"] @ d["transl"][i] + d["offset"])[None]  # and move it to its place on the floor
                cam = SimpleNamespace(FoVx=focal2fov(K[0, 0], W), FoVy=focal2fov(K[1, 1], H), image_height=H,
                                      image_width=W, world_view_transform=wvt, full_proj_transform=full,
                                      camera_center=center, smpl_param=to_cuda(q), big_pose_smpl_param=big_param,
                                      big_pose_world_vertex=big_xyz)
                if side == 1 and student_frame in errors:
                    out = render_tinted(cam, g, pipe, black, *gaussian_tints(weights, errors[student_frame]))
                else:
                    out = render(cam, g, pipe, black)
                layers.append((out["render"], out["render_alpha"], out["render_depth"]))

            # Combine them, write each name above its dancer's head, the left video's time in the corner and the
            # color key if the student is tinted, and save the frame.
            img = (composite(layers, black).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            for d, label in zip(dancers, labels):
                top = d["placed"][i][d["placed"][i][:, 1].argmax()]
                u, v = project((top + np.array([0, 0.12, 0]))[None], R_cam, T_cam, K)[0]
                size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)[0]
                cv2.putText(img, label, (int(u - size[0] / 2), int(max(30, v))), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                            (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(img, f"{pairs[0][i] / motions[0][1]:5.1f} s", (16, H - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (200, 200, 200), 2, cv2.LINE_AA)
            if errors:
                cv2.putText(img, f"red: over {RED_OVER} deg off", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (200, 200, 200), 2, cv2.LINE_AA)
            cv2.imwrite(os.path.join(tmp, f"{i:05d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])

    # Save the middle frame as still.jpg, every frame in side_by_side.mp4, and about 10 frames per sec in preview.gif.
    n = len(pairs[0])
    shutil.copy(os.path.join(tmp, f"{n // 2:05d}.jpg"), os.path.join(a.out, "still.jpg"))
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", f"{fps_out:.3f}", "-i", os.path.join(tmp, "%05d.jpg"),
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                    os.path.join(a.out, "side_by_side.mp4")], check=True)
    step = max(1, int(round(fps_out / 10)))
    small = [Image.open(os.path.join(tmp, f"{k:05d}.jpg")).resize((W // 2, H // 2)) for k in range(0, n, step)]
    small[0].save(os.path.join(a.out, "preview.gif"), save_all=True, append_images=small[1:],
                  duration=int(1000 * step / fps_out), loop=0)
    shutil.rmtree(tmp)
    print("Saved side_by_side.mp4, preview.gif and still.jpg to", a.out)


if __name__ == "__main__":
    main()
