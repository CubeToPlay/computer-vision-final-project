"""Train one GauHuman appearance per dancer and attach it to the matched SMPL-X motions."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE / "GauHuman"
ITERATIONS = 1200


# FlowHMR already cropped the RGB clip to the tracked interval. Keep these indices local.
def flow_input(run, role):
    source = run / "flow_motion" / role
    (source / "preprocess").mkdir(parents=True, exist_ok=True)
    motion = np.load(run / "flowhmr" / f"{role}_smplx.npz")
    boxes = np.load(run / "flow_tracks" / f"{role}_bbox.npz")["bbox"]
    pose = motion["incam_fullpose"]
    if len(boxes) != len(pose):
        raise ValueError(f"{role} has different numbers of tracked boxes and poses")
    params = dict(global_orient=pose[:, 0], body_pose=pose[:, 1:22].reshape(len(pose), 63),
                  transl=motion["incam_transl"], betas=motion["incam_betas"],
                  left_hand_pose=motion["left_hand_pose"], right_hand_pose=motion["right_hand_pose"])
    fits = {k: torch.from_numpy(v) for k, v in params.items()}
    torch.save(dict(smpl_params_incam=fits, K_fullimg=torch.from_numpy(motion["K"])),
               source / "hmr4d_results.pt")
    torch.save(dict(bbx_xyxy=torch.from_numpy(boxes)), source / "preprocess/bbx.pt")
    shutil.copyfile(run / "flowhmr" / f"{role}_rgb.mp4", source / "0_input_video.mp4")
    return source


# The same recording can have several dancers. Include the selected track in the cache key.
def avatar_name(source):
    digest = hashlib.sha256()
    for name in ("0_input_video.mp4", "preprocess/bbx.pt", "hmr4d_results.pt"):
        with (source / name).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return "dance_" + digest.hexdigest()[:24]


def train(source, name):
    data = REPO / "data/gvhmr" / name
    output = REPO / "output/gvhmr" / name
    if (output / f"point_cloud/iteration_{ITERATIONS}/point_cloud.ply").is_file() and (
            output / f"mlp_ckpt/iteration_{ITERATIONS}/ckpt.pth").is_file():
        return

    def run(script, *args):
        subprocess.run([sys.executable, str(script), *map(str, args)], cwd=REPO, check=True)

    run(HERE / "prepare_gvhmr.py", source, data, "--scale", 0.5)
    run(HERE / "sam2_masks.py", data)
    run("train.py", "-s", data, "--eval", "--exp_name", f"gvhmr/{name}", "--port", 0,
        "--motion_offset_flag", "--smpl_type", "smplx", "--actor_gender", "neutral",
        "--iterations", ITERATIONS, "--test_iterations", ITERATIONS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    folder = args.run.resolve()
    actors = {}
    for role in ("teacher", "student"):
        # When both methods are available, hold appearance fixed and vary only motion.
        source = folder / "motion" / role
        if not source.is_dir():
            source = flow_input(folder, role)
        name = avatar_name(source)
        train(source, name)
        actors[role] = name
    (folder / "avatars.json").write_text(json.dumps(actors, indent=2))


if __name__ == "__main__":
    main()
