# Grade two dance videos

Start with one teacher recording and one student recording of the same routine. **Stage 1** runs GVHMR on each recording. **Stage 2** compares the recovered poses and renders both SMPL-X meshes in `comparison.mp4`.

Run the Bash blocks in order from the team repository root. Use the same terminal so the variables carry over between stages.

## Run both models

Use one dancer per video and a fixed camera. From the repository root on LabComputer:

```bash
cd pose_eval
conda activate gvhmr
python run_pipeline.py --teacher videos/teacher.mov --student videos/student.mov
```

For a new machine, complete the setup below first. Both models run by default. Append any of these options to the command:

- `--model gvhmr` or `--model flowhmr` runs just one.
- `--redo-teacher` reruns teacher recovery for each selected model, even if cached.
- `--offset 5` matches teacher frame 0 to student frame 5 on the 30 fps timeline.
- `--output results/pipeline/take2` keeps another comparison. The default is `results/pipeline/`, with a subfolder for each model. Reusing the same output replaces that model's results.
- `--cache /path/to/private/cache` changes the local cache. LabComputer's .motion_cache points to the secondary SSD.

The runner converts clips to 30 fps and caches each recording by content, dancer role and model. Unchanged recordings reuse motion. Replacing a file under the same name triggers fresh inference. If model weights or conversion settings change, use a fresh cache. Grading and rendering run every time. Check the terminal exit status before using an existing results folder.

### FlowHMR setup for a new machine

Install [FlowHMR V2M](https://github.com/flowhmr/flowhmr/blob/534f5a1f3041f728517657ebe1f88380811a0075/docs/install.md) in `pose_eval/FlowHMR` at revision `534f5a1f3041f728517657ebe1f88380811a0075` with the SAM submodule, authorized SAM weights, neutral AMASS SMPL-H, joint regressor, YOLO26m and flowhmr_latest. Use a separate flowhmr Conda environment. Activate gvhmr to run the pipeline. The runner finds the sibling flowhmr environment or accepts `--flow-python /path/to/flowhmr/bin/python`.

FlowHMR mode still needs the GVHMR checkout and ViTPose weights for the 2D camera fit. It does not run GVHMR 3D inference. The converter preserves the SMPL-H pelvis trajectory and local rotations, uses neutral SMPL-X shape and keeps finger rotations. The fixed camera is estimated from torso and limb keypoints, excluding wrists. Camera alignment is approximate. Check `camera_fit_px` in each motion NPZ and inspect the overlays. The 21 joint score includes wrists and excludes fingers. Use the source frame indices in details.npz if detection starts late.

## One-time setup

Use Linux x86-64 with an NVIDIA GPU, a CUDA 12.1-compatible driver, Conda, Git and FFmpeg. On LabComputer, run `cd pose_eval` and `conda activate gvhmr`, then skip to Stage 1 if the models are already installed.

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
mkdir -p videos checkpoints
```

- Follow [GVHMR's model setup](https://github.com/zju3dv/GVHMR/blob/ee960bb6e2ea2d381aa97f08e9b71ef320b624b1/docs/INSTALL.md#inputs--outputs) for the GVHMR, HMR2, ViTPose and YOLO weights under `GVHMR/inputs/checkpoints/`. Put the licensed neutral models in `body_models/smpl/SMPL_NEUTRAL.pkl` and `body_models/smplx/SMPLX_NEUTRAL.npz` under that directory.
- Extract the [PoseScript retrieval checkpoint](https://download.europe.naverlabs.com/ComputerVision/PoseFix/ret_distilbert_dataPSA2ftPSH2.zip) into `pose_eval/checkpoints/`. The command below expects `ret_distilbert_dataPSA2ftPSH2/seed1/checkpoint_best.pth` inside it.

## Manual GVHMR alternative

The two stages below are equivalent to running GVHMR separately. Skip them if you used run_pipeline.py.

### Stage 1 — Recover motion from your videos

From `pose_eval/`, put your recordings in `videos/` and edit the first three variables below. Use a **new run name** each time you change the videos. GVHMR reuses predictions when the output path already exists. Use letters, numbers and underscores in the run name.

```bash
RUN=practice_01
TEACHER="videos/teacher.mov"
STUDENT="videos/student.mov"

# Convert both recordings to 30 fps so the motion and video frames stay aligned.
mkdir -p "videos/$RUN"
ffmpeg -n -i "$TEACHER" -an -vf fps=30 -c:v libx264 -pix_fmt yuv420p "videos/$RUN/teacher.mp4"
ffmpeg -n -i "$STUDENT" -an -vf fps=30 -c:v libx264 -pix_fmt yuv420p "videos/$RUN/student.mp4"

# Run from GVHMR so its relative model paths resolve. The subshell returns to pose_eval.
(
  cd GVHMR || exit 1
  export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
  python tools/demo/demo.py --video "../videos/$RUN/teacher.mp4" --output_root "outputs/$RUN" -s
  python tools/demo/demo.py --video "../videos/$RUN/student.mp4" --output_root "outputs/$RUN" -s
)
```

Use `-s` for a stationary camera. Remove it for any clip recorded with a moving camera. If a command fails, fix it before continuing.

Check `GVHMR/outputs/$RUN/teacher/` and `GVHMR/outputs/$RUN/student/`. Each should contain `hmr4d_results.pt` (motion predictions) and `0_input_video.mp4` (matching video). Use these processed clips for grading.

### Stage 2 — Compare the two performances

Run from `pose_eval/` with the same `RUN`. To regrade saved motion in a new terminal, activate `gvhmr` and set `RUN=practice_01` again. For the original lab recordings under `GVHMR/outputs/demo/`, use `RUN=demo`.

```bash
DEMO="GVHMR/outputs/${RUN:?Set RUN to the Stage 1 folder name}"
CHECKPOINTS=./checkpoints
# LabComputer stores the retrieval checkpoint in the original sibling folder.
if [ ! -f "$CHECKPOINTS/ret_distilbert_dataPSA2ftPSH2/seed1/checkpoint_best.pth" ]; then
  CHECKPOINTS=../../pose_eval/checkpoints
fi

python evaluate_poses_GVHMR.py --assets-root . \
  --teacher "$DEMO/teacher/hmr4d_results.pt" \
  --student "$DEMO/student/hmr4d_results.pt" \
  --teacher-video "$DEMO/teacher/0_input_video.mp4" \
  --student-video "$DEMO/student/0_input_video.mp4" \
  --checkpoint "$CHECKPOINTS/ret_distilbert_dataPSA2ftPSH2/seed1/checkpoint_best.pth" \
  --output "results/$RUN"
```

Add `--offset 5` to pair teacher frame 0 with student frame 5. The grader uses a fixed offset and scores only overlapping frames. Each score combines 35% PoseScript similarity, 35% local rotation similarity across 21 joints (including wrists) and 30% bone direction similarity. Pelvis centering and initial heading alignment preserve turns during the dance.

## Open results/$RUN/

- **comparison.mp4** shows both SMPL-X meshes, the student's color-coded bone errors and the per-frame score.
- **summary.json** and **frame_scores.csv** contain overall and per-frame scores.
- **details.npz** contains joint coordinates, matched frame indices and rotation and bone errors in degrees.
- **teacher_smplx.npz** and **student_smplx.npz** contain full motion tracks and camera intrinsics. See **GAUHUMAN.md** and **gauhuman_io.py** for using the tracks with the clean RGB copies.

Keep personal videos, generated motion and licensed model files local unless sharing is approved.
