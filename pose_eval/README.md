# CSCI 5561 Final Project
- Members: Pearl Jain, Adam Yaj, Su Yeon Han

# Dance assessment

Compare two recordings or pick two dancers from a group video. The app scores matched poses and displays RGB footage, SMPL-X meshes or trained GauHuman avatars.

## Run the gallery without installing models

After cloning, open `gallery/stationary/index.html` from your local checkout in a current Chrome or Edge browser with WebGL 2 enabled. The file includes the animated avatars and scores. No Python, Conda, CUDA or model downloads are required.

Alternatively, with Bash and Python 3.7+ run this from the repository root.

```bash
bash pose_eval/run_ui.sh --gallery
```

Open [the local gallery](http://127.0.0.1:8000/). Select **Accurate**, **Wrong angles** or **Inaccurate**. Drag to rotate, scroll to zoom and scrub the timeline. Turn on **Highlight student differences** to see where limb directions differ.

- **Motion recovery** selects GVHMR or FlowHMR. FlowHMR includes hand poses converted from SMPL-H to SMPL-X.
- **View** switches between SMPL-X meshes and GauHuman avatars. Both motion methods animate the same GVHMR-trained avatars.
- **Grading** switches between Baseline and Choreography. See the [gallery guide](../gallery/README.md) for the scoring differences.

The remaining installation steps are only for processing new videos.

## Install for new videos

```bash
cd pose_eval
conda create -y -n gvhmr python=3.10
conda activate gvhmr

git clone https://github.com/zju3dv/GVHMR.git GVHMR
git -C GVHMR checkout ee960bb6e2ea2d381aa97f08e9b71ef320b624b1
git clone https://github.com/naver/posescript.git posescript
git -C posescript checkout 15c8958a7130e6fda225710249324d3b6f5a75de

python -m pip install numpy==1.23.5 wheel setuptools
python -m pip install --no-build-isolation chumpy==0.70
python -m pip install -r GVHMR/requirements.txt
python -m pip install -e ./GVHMR
python -m pip install -r requirements.txt
python -m venv .ui
.ui/bin/python -m pip install -r user-interface/requirements.txt
```

Download model weights separately. Paths below are relative to `pose_eval/`.

- **Motion and grading.** Follow [GVHMR setup](https://github.com/zju3dv/GVHMR/blob/ee960bb6e2ea2d381aa97f08e9b71ef320b624b1/docs/INSTALL.md#inputs--outputs). Install the licensed neutral SMPL and SMPL-X models under `GVHMR/inputs/checkpoints/body_models/`. Extract the [PoseScript checkpoint](https://download.europe.naverlabs.com/ComputerVision/PoseFix/ret_distilbert_dataPSA2ftPSH2.zip) into `checkpoints/`.
- **Interactive viewer.** Complete [GauHuman setup](../gauhuman/README.md) in `../gauhuman/`. With `gvhmr` active, use `python -m venv --system-site-packages gauhuman-venv` for its first step to reuse CUDA PyTorch3D. Finish the setup even for mesh viewing.
- **FlowHMR (optional).** Follow [FlowHMR setup](https://github.com/flowhmr/flowhmr/blob/534f5a1f3041f728517657ebe1f88380811a0075/docs/install.md) in `FlowHMR/` using a separate `flowhmr` Conda environment. Include the SAM submodule, authorized SAM weights and neutral SMPL-H model. Keep GVHMR's ViTPose weights for camera fitting.
- **Group tracking (optional).** Follow [dancer selection setup](../select_dancers/README.md) for SAM 2 segmentation.

## Run the full app

```bash
# From pose_eval/
conda activate gvhmr
bash run_ui.sh
```

Open [localhost:8000](http://127.0.0.1:8000). In **Upload videos**, choose **GVHMR**, **FlowHMR** (stationary camera) or **Both**, then click **Evaluate**. Choose **FlowHMR** alone for FlowHMR-trained avatars. Uncheck **Build GauHuman avatars** for faster grading.

**Baseline** is the default. **Choreography** allows small timing and posture differences and saves separate scores. Each run gets a new folder under `results/runs/`.

## Where to edit

| File | Responsibility |
|---|---|
| `run_ui.sh` | Starts the local server |
| `user-interface/user_interface.py` | **Main Gradio app** with tabs, controls and callbacks |
| `user-interface/model_util.py` | Experiment presets, model jobs and downloads |
| `user-interface/viewer.py`, `user-interface/viewer.html` | Frame requests, playback and camera controls |
| `run_pipeline.py`, `flow_to_smplx.py` | Motion recovery, caching and SMPL-H to SMPL-X conversion |
| `evaluate_poses_GVHMR.py`, `grade_choreography.py` | Baseline and choreography grading |
| `test_grade_choreography.py` | Checks alignment and scoring rules |
| `gauhuman_io.py`, `cam_utils.py` | Export SMPL-X motion and project joints into video frames |
| `../select_dancers/select_dancer.py` | Tracks and selects dancers for GVHMR |
| `../gauhuman/build_avatars.py`, `../gauhuman/live_scene.py` | Trains avatars and renders both dancers |
