"""Render one matched pair at a time with a shared, movable camera."""
import argparse
import json
import re
import os
import sys
import traceback
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

# GauHuman resolves its SMPL-X assets relative to its checkout.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "GauHuman"))
sys.path.insert(1, str(HERE.parent / "pose_eval"))
from arguments import PipelineParams
from gaussian_renderer import render
from scene.gvhmr_reader import big_pose, smplx_model
from utils.graphics_utils import focal2fov, getProjectionMatrix_refine, getWorld2View2

from gauhuman_io import params
from evaluate_poses_GVHMR import overlay
from error_colors import joint_tints
from render_errors import render_tinted, skinning_weights
from render_together import composite, facing_turn, load_avatar, look_at, project, to_cuda

W, H = 960, 540
K = np.array([[850, 0, W / 2], [0, 850, H / 2], [0, 0, 1]], np.float32)
ROLES = ("teacher", "student")
COLORS = [(53, 114, 205), (15, 143, 121)]


# Keep the nearest canonical vertex fixed while the camera or dancer moves.
class Neighbors(torch.nn.Module):
    def __init__(self, avatar, vertices):
        super().__init__()
        self.nearest = avatar.knn(vertices[None], avatar.get_xyz[None])

    def forward(self, ref, query):
        return self.nearest


@lru_cache(maxsize=4)
def actor(name):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Invalid local avatar name")
    avatar = load_avatar(f"output/gvhmr/{name}", 1200)
    avatar.knn = Neighbors(avatar, big_xyz)
    return avatar, skinning_weights(avatar, big_xyz)


# Only the matched indices and errors change between grading modes.
def motion_folder(path):
    return path.parent if path.name == "choreography" else path


# Pose the SMPL-X mesh once per matched frame. Keep fingers and apply the hand mean once.
def dancer(path, role, indices, side):
    data = dict(np.load(motion_folder(path) / f"{role}_smplx.npz", allow_pickle=False))
    frames = [params(data, int(f)) for f in indices]
    inputs = {k: torch.from_numpy(np.concatenate([p[k] for p in frames])).cuda() for k in frames[0]}
    turn = facing_turn(inputs["global_orient"].cpu().numpy(), 30).astype(np.float32)
    rotation = torch.from_numpy(turn).cuda()
    translations = inputs.pop("transl") @ rotation.T
    vertices, poses, joints = [], [], []
    for start in range(0, len(indices), 32):
        batch = {key: value[start:start + 32] for key, value in inputs.items()}
        out = model(**batch, transl=torch.zeros_like(batch["global_orient"]), return_full_pose=True)
        vertices.append(out.vertices @ rotation.T)
        poses.append(out.full_pose)
        joints.append(out.joints[:, :22] @ rotation.T)

    # Preserve each dancer's travel. Leave a gap between the two motion ranges.
    xyz = torch.cat(vertices) + translations[:, None]
    lo, hi = xyz.amin((0, 1)), xyz.amax((0, 1))
    shift = torch.stack([-hi[0] - 0.16 if side == 0 else -lo[0] + 0.16, -lo[1], -(hi[2] + lo[2]) / 2])
    xyz += shift
    top = xyz.amax(1)
    bottom = xyz.amin(1)
    labels = (top + bottom) / 2
    labels[:, 1] = top[:, 1] + 0.11
    # Keep the keypoints in the same world coordinates as the mesh while orbiting.
    skeleton = (torch.cat(joints) + translations[:, None] + shift).cpu().numpy()
    return SimpleNamespace(joints=skeleton, vertices=xyz, poses=torch.cat(poses), turn=rotation, transl=translations + shift,
                           labels=labels.cpu().numpy(), shapes=torch.cat([inputs["betas"], inputs["expression"]], 1))


@lru_cache(maxsize=3)
def scene(path, version):
    details = np.load(path / "details.npz")
    dancers = [dancer(path, role, details[role + "_frames"], side) for side, role in enumerate(ROLES)]
    bounds = torch.stack([fn(d.vertices, (0, 1)) for fn in (torch.amin, torch.amax) for d in dancers]).cpu().numpy()
    lo, hi = bounds.min(0), bounds.max(0)
    center = (lo + hi) / 2
    center[1] += 0.06
    distance = max((hi[0] - lo[0]) / W, (hi[1] - lo[1] + 0.35) / H) * K[0, 0] * 1.1 + (hi[2] - lo[2]) / 2
    return dancers, center, distance, details["bone_errors"]


# Rasterize both meshes with one depth buffer and the same camera as the Gaussians.
def mesh_view(dancers, frame, rotation, translation, background, errors):
    from pytorch3d.renderer import rasterize_meshes
    from pytorch3d.structures import Meshes

    points = torch.cat([d.vertices[frame] for d in dancers])
    cam = points @ torch.as_tensor(rotation, device="cuda", dtype=torch.float32)
    cam += torch.as_tensor(translation, device="cuda", dtype=torch.float32)
    xy = -cam[:, :2] * (2 * K[0, 0] / H) / cam[:, 2:].clamp_min(0.001)
    faces = torch.cat([model.faces_tensor, model.faces_tensor + len(points) // 2])
    mesh = Meshes([torch.cat([xy, cam[:, 2:]], 1)], [faces])
    idx = rasterize_meshes(mesh, image_size=(H, W), faces_per_pixel=1, bin_size=64, max_faces_per_bin=len(faces))[0][0, :, :, 0]
    normals = Meshes([cam], [faces]).faces_normals_packed()
    light = torch.tensor([0.35, 0.45, 0.82], device="cuda")
    shade = 0.42 + 0.58 * (normals @ light).abs()
    colors = torch.tensor(COLORS, device="cuda").float().div(255).repeat_interleave(len(faces) // 2, dim=0)
    if errors is not None:
        rgb, alpha = [torch.from_numpy(v).cuda() for v in joint_tints(errors)]
        weights = model.lbs_weights[model.faces_tensor].mean(1)
        colors[len(faces) // 2:] = colors[len(faces) // 2:] * (1 - weights @ alpha[:, None]) + weights @ (rgb * alpha[:, None])
    rgb = (colors * shade[:, None])[idx]
    return torch.where((idx >= 0)[..., None], rgb, background)


# Read clean RGB frames using the grader's matched indices, including any student offset.
@lru_cache(maxsize=3)
def recordings(path, version):
    with np.load(path / "details.npz") as details:
        clips = []
        for role in ROLES:
            cap = cv2.VideoCapture(str(motion_folder(path) / f"{role}_rgb.mp4"))
            clips.append((cap, details[role + "_frames"], details[role + "_xy"]))
        return clips, details["bone_errors"]


def pixel_view(path, frame, highlight):
    clips, errors = recordings(path, (path / "details.npz").stat().st_mtime_ns)
    panels = []
    for side, (cap, indices, points) in enumerate(clips):
        index = int(indices[frame])
        if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != index:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = cap.read()
        if not ok:
            raise ValueError(f"Cannot read {ROLES[side]} frame {index}")

        # Preserve the original aspect ratio, including portrait recordings.
        height, width = image.shape[:2]
        scale = min(810 / width, 540 / height)
        w, h = round(width * scale), round(height * scale)
        image = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
        if highlight:
            overlay(image, points[index] * scale, errors[frame] if side else None)
        cv2.rectangle(image, (10, 10), (126, 44), COLORS[side][::-1], -1)
        cv2.putText(image, ROLES[side].title(), (25, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.68,
                    (255, 255, 255), 2, cv2.LINE_AA)
        panels.append(cv2.copyMakeBorder(image, (540-h)//2, (541-h)//2, 0, 0, cv2.BORDER_CONSTANT))
    return cv2.imencode(".jpg", np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 94])[1].tobytes()


def draw(path, frame, yaw, elevation, zoom, pan_x, pan_y, mode, highlight, training="original"):
    if mode == "pixels":
        return pixel_view(path, frame, highlight)

    dancers, center, distance, errors = scene(path, (path / "details.npz").stat().st_mtime_ns)
    a, b = np.radians([yaw, elevation])
    target = center + [np.cos(a) * pan_x, pan_y, -np.sin(a) * pan_x]
    eye = target + distance / zoom * np.array([np.sin(a) * np.cos(b), np.sin(b), np.cos(a) * np.cos(b)])
    rotation, translation = look_at(eye, target, np.array([0., 1., 0.]))
    error = errors[frame] if highlight else None
    bg = torch.tensor([0.946, 0.959, 0.98], device="cuda")
    if mode == "mesh":
        image = mesh_view(dancers, frame, rotation, translation, bg, error)
    else:
        # Change the trained appearance without changing the motion, frame or camera.
        manifest = "avatars_flowhmr.json" if training == "flowhmr" else "avatars.json"
        names = json.loads((motion_folder(path).parent / manifest).read_text())
        view = torch.tensor(getWorld2View2(rotation, translation)).T.cuda()
        layers = []
        for side, d in enumerate(dancers):
            avatar, weights = actor(names[ROLES[side]])
            pose = dict(poses=d.poses[frame:frame+1], shapes=d.shapes[frame:frame+1],
                        R=d.turn, Th=d.transl[frame:frame+1])
            camera = SimpleNamespace(FoVx=focal2fov(K[0, 0], W), FoVy=focal2fov(K[1, 1], H),
                                     image_height=H, image_width=W, world_view_transform=view,
                                     full_proj_transform=view @ projection, camera_center=view.inverse()[3, :3],
                                     smpl_param=pose, big_pose_smpl_param=big_params, big_pose_world_vertex=big_xyz)
            if side == 1 and error is not None:
                rgb, alpha = [torch.from_numpy(v).cuda() for v in joint_tints(error)]
                out = render_tinted(camera, avatar, pipe, black, weights @ alpha[:, None],
                                    weights @ (rgb * alpha[:, None]), layers=True)
            else:
                out = render(camera, avatar, pipe, black)
            layers.append((out["render"], out["render_alpha"], out["render_depth"]))
        image = composite(layers, bg).permute(1, 2, 0)

    # Project the names with the same camera so they follow the dancers through turns.
    img = cv2.cvtColor((image.clamp(0, 1) * 255).byte().cpu().numpy(), cv2.COLOR_RGB2BGR)
    if mode == "mesh" and highlight:
        for side, dancer_data in enumerate(dancers):
            points = project(dancer_data.joints[frame], rotation, translation, K)
            overlay(img, points, error if side else None)

    labels = project(np.stack([d.labels[frame] for d in dancers]), rotation, translation, K)
    for i, (u, v) in enumerate(labels):
        if abs(u - W / 2) > W * 0.6:
            continue
        x, y = int(np.clip(u, 60, W - 60)), int(np.clip(v, 25, H - 22))
        if i and abs(labels[0, 0] - u) < 110 and abs(labels[0, 1] - v) < 34:
            y += 34
        cv2.rectangle(img, (x-52, y-16), (x+52, y+14), COLORS[i][::-1], -1)
        cv2.putText(img, ROLES[i].title(), (x-36, y+6), cv2.FONT_HERSHEY_SIMPLEX, 0.59,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()


if __name__ == "__main__":
    # Reserve stdout for length-prefixed frames. Model logs go to stderr.
    stream = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    with torch.no_grad():
        model = smplx_model()
        bp, xyz, _ = big_pose(model)
        big_params, big_xyz = to_cuda(bp), torch.from_numpy(xyz).float().cuda()
        model = model.cuda().eval()
        black = torch.zeros(3, device="cuda")
        projection = getProjectionMatrix_refine(torch.tensor(K).cuda(), H, W, 0.001, 1000).T
        parser = argparse.ArgumentParser()
        pipe = PipelineParams(parser).extract(parser.parse_args([]))
        for line in sys.stdin:
            try:
                path, *args = json.loads(line)
                data = draw(Path(path), *args)
            except Exception:
                traceback.print_exc()
                data = b""
            stream.write(len(data).to_bytes(4, "big") + data)
            stream.flush()
