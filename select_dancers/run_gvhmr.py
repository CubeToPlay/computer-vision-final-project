"""Run GVHMR on one dancer's folder made by select_dancer.py pick.

    python run_gvhmr.py <dancer folder> [--static_cam]

Runs the same steps as GVHMR's tools/demo/demo.py (ViTPose, image features, GVHMR) and writes
hmr4d_results.pt, without the demo's mesh videos, which need PyTorch3D's compiled renderer.
"""
import argparse
import functools
import os
import sys
import types
from pathlib import Path

import torch

# Stand in for PyTorch3D's compiled part when it is missing.
# GVHMR only uses PyTorch3D's plain-PyTorch rotation code, so the compiled part is never called.
try:
    import pytorch3d._C
except ImportError:
    _C = types.ModuleType("pytorch3d._C")
    _C.EPS, _C.MAX_UINT = 1e-6, 2**32 - 1
    sys.modules["pytorch3d._C"] = _C

# Load GVHMR's checkpoints, which store settings that newer PyTorch rejects by default.
# Only use trusted GVHMR checkpoints.
torch.load = functools.partial(torch.load, weights_only=False)


# Run GVHMR the way its demo does, with the output folder set to the dancer's folder.
def main():
    parser = argparse.ArgumentParser(description="Run GVHMR on one picked dancer's folder.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--static_cam", action="store_true",
                        help="the camera doesn't move (skips camera tracking)")
    args = parser.parse_args()

    # Stop if pick has not run, since without bbx.pt GVHMR would choose a person itself.
    folder = args.folder.resolve()
    for needed in ("0_input_video.mp4", "preprocess/bbx.pt"):
        if not (folder / needed).exists():
            sys.exit(f"Missing {folder / needed}. Run select_dancer.py pick first.")

    # Import GVHMR only after the check, since it loads slowly.
    import hydra
    from hydra import compose, initialize_config_module
    from hmr4d import PROJ_ROOT
    from hmr4d.configs import register_store_gvhmr
    from hmr4d.utils.net_utils import detach_to_cpu

    # Load GVHMR's demo steps from its own folder, where its settings expect to run.
    os.chdir(PROJ_ROOT)
    sys.path.insert(0, str(PROJ_ROOT / "tools/demo"))
    import demo

    # Build the demo's settings with the output folder set to the dancer's folder.
    overrides = [f"video_name='{folder.name}'", f"output_root='{folder.parent}'",
                 f"static_cam={args.static_cam}", "verbose=False", "use_dpvo=False"]
    with initialize_config_module(version_base="1.3", config_module="hmr4d.configs"):
        register_store_gvhmr()
        cfg = compose(config_name="demo", overrides=overrides)

    # Run ViTPose and image features on our boxes instead of GVHMR's own tracker, then GVHMR itself.
    demo.run_preprocess(cfg)
    model = hydra.utils.instantiate(cfg.model, _recursive_=False)
    model.load_pretrained_model(cfg.ckpt_path)
    pred = model.eval().cuda().predict(demo.load_data_dict(cfg), static_cam=cfg.static_cam)

    # Save the results on the CPU so they open on any computer.
    torch.save(detach_to_cpu(pred), cfg.paths.hmr4d_results)
    print("GVHMR results:", cfg.paths.hmr4d_results)


if __name__ == "__main__":
    main()
