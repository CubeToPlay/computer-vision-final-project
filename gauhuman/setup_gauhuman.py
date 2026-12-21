"""
One-time setup: clone GauHuman, let it read our GVHMR videos, and compile its CUDA extensions.

Usage: python setup_gauhuman.py --smplx /path/to/SMPLX_NEUTRAL.npz  (or the SMPL-X zip that contains it)
"""
import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

# GauHuman is cloned next to this file.
HERE = Path(__file__).resolve().parent
REPO = HERE / "GauHuman"

# The GauHuman and SAM 2.1 versions this code was tested with.
COMMIT = "732ec0d6783a29743f607cc0dce34ac08f57d0b0"
SAM2 = "git+https://github.com/facebookresearch/sam2.git@2b90b9f5ceec907a1c18123530e92e794ad901a4"

# GauHuman picks its data loader from the data path; ours handles any path containing 'gvhmr'.
# LOADER goes into GauHuman's scene/__init__.py just before ANCHOR.
ANCHOR = "        elif 'zju_mocap_refine' in args.source_path:"
LOADER = ("        elif 'gvhmr' in args.source_path:\n"
          "            from scene.gvhmr_reader import readGVHMRInfo\n"
          "            scene_info = readGVHMRInfo(args.source_path, args.white_background, args.exp_name, args.eval)\n")


# Print a command and run it, stopping if it fails.
def run(*cmd, **kwargs):
    print("$", *cmd, flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kwargs)


# Add #include <header> to a C++ file, which GCC 13 (Ubuntu 24.04) no longer includes implicitly.
def add_include(path, header):
    # Put it before the first #include, or at the top if there is none.
    text = path.read_text()
    if f"#include <{header}>" not in text:
        i = max(text.find("#include"), 0)
        path.write_text(text[:i] + f"#include <{header}>\n" + text[i:])


# Copy SMPLX_NEUTRAL.npz, or take it out of the zip from smpl-x.is.tue.mpg.de, and check it really is SMPL-X.
def copy_smplx(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(src) and src.suffix != ".npz":  # an .npz is a zip too
        with zipfile.ZipFile(src) as z:
            names = [n for n in z.namelist() if Path(n).name == "SMPLX_NEUTRAL.npz"]
            if not names:
                sys.exit(f"No SMPLX_NEUTRAL.npz in {src}. Download the SMPL-X model files (npz version).")
            with z.open(names[0]) as f, open(dest, "wb") as g:
                shutil.copyfileobj(f, g)
    else:
        shutil.copy(src, dest)

    # Delete it and stop unless it has SMPL-X's 10475 vertices and 55 joints.
    m = np.load(dest, allow_pickle=True)
    if "v_template" not in m or m["v_template"].shape != (10475, 3) or m["weights"].shape[1] != 55:
        dest.unlink()
        sys.exit(f"{src} isn't the SMPL-X body model. Use SMPLX_NEUTRAL.npz, not SMPL, SMPL+H or the .pkl.")


# Set up GauHuman once: clone it, add our loader and stand-ins, and compile its CUDA extensions.
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smplx", type=Path, required=True, help="SMPLX_NEUTRAL.npz from smpl-x.is.tue.mpg.de")
    smplx = ap.parse_args().smplx

    # Clone GauHuman at the tested commit and copy in the SMPL-X model.
    # The model is checked before the slow part, so a wrong file stops early.
    if not REPO.is_dir():
        run("git", "clone", "--recursive", "https://github.com/skhu101/GauHuman.git", REPO)
    run("git", "-C", REPO, "checkout", "-q", COMMIT)
    run("git", "-C", REPO, "submodule", "update", "--init", "--recursive")
    copy_smplx(smplx, REPO / "assets/models/smplx/SMPLX_NEUTRAL.npz")

    # Add the C++ headers that newer compilers need.
    rasterizer = REPO / "submodules/diff-gaussian-rasterization/cuda_rasterizer"
    for name in ("rasterizer_impl.h", "forward.h", "backward.h"):
        add_include(rasterizer / name, "cstdint")
    add_include(REPO / "submodules/simple-knn/simple_knn.cu", "cfloat")

    # Copy in our data loader, and a stand-in for KNN_CUDA, whose download link is gone.
    shutil.copy(HERE / "gauhuman_helper/gvhmr_reader.py", REPO / "scene/gvhmr_reader.py")
    (REPO / "knn_cuda").mkdir(exist_ok=True)
    shutil.copy(HERE / "gauhuman_helper/knn_cuda_shim.py", REPO / "knn_cuda/__init__.py")

    # Tell GauHuman to use our loader for data paths containing 'gvhmr'.
    init = REPO / "scene/__init__.py"
    if "readGVHMRInfo" not in init.read_text():
        if ANCHOR not in init.read_text():
            sys.exit("Couldn't find where to add our loader in GauHuman's scene/__init__.py")
        init.write_text(init.read_text().replace(ANCHOR, LOADER + ANCHOR, 1))

    # Install SAM 2.1, and compile GauHuman's CUDA extensions for this GPU only, which is much faster.
    pip = [sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation"]
    run(*pip, SAM2, env=dict(os.environ, SAM2_BUILD_CUDA="0"))
    gpu = "%d.%d" % torch.cuda.get_device_capability()
    run(*pip, "./submodules/diff-gaussian-rasterization", "./submodules/simple-knn",
        cwd=REPO, env=dict(os.environ, TORCH_CUDA_ARCH_LIST=gpu))

    print("GauHuman is ready.")


if __name__ == "__main__":
    main()
