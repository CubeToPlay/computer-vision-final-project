"""Bake selected saved comparisons into an offline browser gallery."""
import argparse
import base64
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LIBRARY = ROOT / "pose_eval/results/library"


# Store arrays separately so the browser can unpack only the selected scene.
def pack(data, dtype="f"):
    if hasattr(data, "detach"):
        data = data.detach().cpu().numpy()
    raw = np.asarray(data, dtype=dtype)
    if not np.isfinite(raw).all():
        raise ValueError("Invalid animation data")
    return [dtype, base64.b64encode(gzip.compress(raw.tobytes(), 2)).decode()]


# Compress the small position changes left over after skeletal animation.
def compress(delta, rank, mesh=False):
    data = delta.flatten(1)
    basis = torch.linalg.eigh(data @ data.T)[1][:, -rank:]
    shapes = basis.T @ data
    scale = shapes.abs().amax(1).clamp_min(1e-7) / (32767 if mesh else 127)
    quantized = (shapes / scale[:, None]).round()
    coeff = basis * scale
    error = (data - coeff @ quantized).reshape(-1, 3).norm(dim=1)
    print("Position error (mm), mean and p95", float(error.mean()*1000),
          float(torch.quantile(error[::max(1, (len(error)+15999999)//16000000)], .95)*1000))
    return dict(coeff=pack(coeff), delta=pack(quantized, "h" if mesh else "b"))


# Keep four skinning weights per splat and transform the ellipsoid axes into rest space.
def appearance(g, weights):
    values, ids = weights.topk(4)
    values = (values / values.sum(1, keepdim=True) * 255).round()
    sparse = torch.zeros_like(weights).scatter_(1, ids, values / values.sum(1, keepdim=True))
    big = get_transform_params_torch(g.SMPL_NEUTRAL, live.big_params)[0]
    rot = (weights @ big.reshape(55, 16)).reshape(-1, 4, 4)[:, :3, :3]
    axes = torch.linalg.solve(rot, build_scaling_rotation(g.get_scaling, g.get_rotation))
    color = torch.cat([.5 + .28209479 * g.get_features[:, 0], g.get_opacity], 1)
    return sparse, dict(ids=pack(ids, "B"), weights=pack(values, "B"), axes=pack(axes),
                        color=pack(color), sh=pack(g.get_features[:, 1:4]))


# Run the trained pose correction on the export machine only.
def animate(d, g, weights):
    xyz = g.get_xyz[None]
    offset = g.lweight_offset_decoder(xyz).permute(0, 2, 1)
    transforms, residuals = [], []
    for i in range(len(d.poses)):
        pose = dict(poses=d.poses[i:i+1], shapes=d.shapes[i:i+1], R=d.turn, Th=d.transl[i:i+1])
        correction = g.pose_decoder(pose["poses"][:, 3:])["Rs"]
        _, world, _, _, _ = g.coarse_deform_c2source(
            xyz, pose, live.big_params, live.big_xyz[None], lbs_weights=offset,
            correct_Rs=correction, return_transl=False)
        matrix = d.turn @ g.s_A[0, :, :3, :]
        matrix[:, :, 3] += pose["Th"]
        transforms.append(matrix)
        blend = (weights @ matrix.reshape(55, 12)).reshape(-1, 3, 4)
        linear = blend[:, :, :3]
        target = world[0] - blend[:, :, 3]
        if i == 0:
            rest = (torch.linalg.pinv(linear, rtol=.01) @ target[:, :, None])
        residuals.append(target - (linear @ rest).squeeze(-1))
    return dict(rest=pack(rest), transforms=pack(torch.stack(transforms)),
                **compress(torch.stack(residuals), 12))


def grades(path, lengths):
    summary = json.loads((path / "summary.json").read_text())
    rows = np.atleast_1d(np.genfromtxt(path / "frame_scores.csv", names=True, delimiter=","))
    with np.load(path / "details.npz") as data:
        frames = np.stack([data[r + "_frames"] for r in live.ROLES], 1)
        assert len(rows) == len(frames) and (frames >= 0).all() and (frames < lengths).all()
        errors = np.stack([joint_errors(row) for row in data["bone_errors"]])
        return dict(total=summary["total"], frames=frames.tolist(), scores=rows["total"].tolist(),
                    errors=pack((errors > 10).astype(int) + (errors > 20), "B"),
                    bones=pack(data["bone_errors"]))


def bake(args):
    live.model = live.smplx_model()
    bp, xyz, _ = live.big_pose(live.model)
    live.big_params, live.big_xyz = live.to_cuda(bp), torch.from_numpy(xyz).float().cuda()
    live.model = live.model.cuda().eval()
    assets, cache, videos, scenes = {}, {}, {}, []
    motions = {}
    for name in args.presets:
        folder = LIBRARY / name
        for model in ["GVHMR", "FlowHMR"]:
            path = folder / model.lower()
            if not (path / "details.npz").exists():
                continue
            people = []
            lengths = []
            with np.load(path / "details.npz") as details:
                for side, role in enumerate(live.ROLES):
                    xy = details[role + "_xy"]
                    lengths.append(len(xy))
                    # Store the shared teacher once per recovery method. Check the actual
                    # track and avatar files before reusing an animation across presets.
                    digest = hashlib.sha256((path / f"{role}_smplx.npz").read_bytes())
                    digest.update(role.encode())
                    digest.update(xy.tobytes())
                    for filename in ["avatars.json", "avatars_flowhmr.json"]:
                        if (folder / filename).exists():
                            digest.update(filename.encode())
                            digest.update(json.loads((folder / filename).read_text())[role].encode())
                    if args.video:
                        clip = (path / f"{role}_rgb.mp4").read_bytes()
                        digest.update(clip)
                    motion_id = digest.hexdigest()
                    people.append(motion_id)
                    if motion_id in motions:
                        continue
                    d = live.dancer(path, role, np.arange(len(xy)), side)
                    print(name, model, role, len(xy))
                    tracks = {}
                    for label, filename in [("FlowHMR" if (folder / "flow_motion").is_dir() else "GVHMR", "avatars.json"), ("FlowHMR", "avatars_flowhmr.json")]:
                        if not (folder / filename).exists():
                            continue
                        key = json.loads((folder / filename).read_text())[role]
                        if key not in cache:
                            g, weights = live.actor(key)
                            sparse, assets[key] = appearance(g, weights)
                            cache[key] = g, sparse
                        tracks[label] = dict(key=key, **animate(d, *cache[key]))
                    if not tracks:
                        raise ValueError(f"Missing avatars for {folder}")
                    v = d.vertices
                    mean = v.mean(0)
                    mesh = dict(rest=pack(mean), **compress(v - mean, 48, True))
                    person = dict(tracks=tracks, mesh=mesh, labels=pack(d.labels), joints=pack(d.joints),
                                  lo=v.amin((0, 1)).tolist(), hi=v.amax((0, 1)).tolist())
                    if args.video:
                        key = hashlib.sha256(clip).hexdigest()
                        videos[key] = base64.b64encode(clip).decode()
                        person.update(video=key, xy=pack(xy))
                    motions[motion_id] = person
            modes = {"Baseline": grades(path, lengths)}
            if (path / "choreography/summary.json").exists():
                modes["Choreography"] = grades(path / "choreography", lengths)
            scenes.append(dict(name=name.replace("_", " ").title(), model=model, people=people, modes=modes))
    if not scenes:
        raise ValueError("No saved comparisons found")
    return dict(scenes=scenes, motions=motions, assets=assets, videos=videos, faces=pack(live.model.faces_tensor, "H"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "dist/Dance-Gallery.html")
    parser.add_argument("--presets", nargs="+", default=["stationary_accurate", "stationary_wrong_angles", "stationary_inaccurate"])
    parser.add_argument("--video", action="store_true", help="Include original RGB footage")
    parser.add_argument("--cache", type=Path, help="Save the baked data separately for viewer development")
    parser.add_argument("--reuse", type=Path, help="Rebuild from already baked data")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.reuse:
        data = args.reuse.read_text()
    else:
        import numpy as np
        import torch
        cache_path = args.cache.resolve() if args.cache else None
        sys.path.insert(0, str(ROOT / "gauhuman"))
        os.chdir(ROOT / "gauhuman/GauHuman")
        import live_scene as live
        from error_colors import joint_errors
        from scene.gaussian_model import get_transform_params_torch
        from utils.general_utils import build_scaling_rotation
        with torch.no_grad():
            data = json.dumps(bake(args), separators=(",", ":"), allow_nan=False)
        if cache_path:
            cache_path.write_text(data)
    output.parent.mkdir(parents=True, exist_ok=True)
    template = (HERE / "viewer.html").read_text()
    output.write_text(template.replace("/*PLAYER*/", (HERE / "player.js").read_text())
                      .replace("/*DATA*/", data.replace("<", r"\u003c")))
    print(output)
