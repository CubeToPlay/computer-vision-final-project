# Offline dance gallery

Open the included [stationary gallery](stationary/index.html) from your local checkout in a current desktop Chrome or Edge browser with WebGL 2 enabled. No Python, server, model downloads, or internet connection are needed. The HTML contains the selected performances. Share it only with people who may view those dancers.

Drag to orbit, Shift-drag to pan, and scroll to zoom. Press Space to play or pause and use the arrow keys to step. Switch between the trained Gaussian avatars and SMPL-X meshes. The score graph and student highlights use saved results. Orange indicates over 10° through 20° of bone direction difference and red indicates over 20°.

To serve the same file from a local web server, run `bash pose_eval/run_ui.sh --gallery` from the repository root with Python 3.7+ and open [the gallery](http://127.0.0.1:8000/). A fresh clone also selects this mode automatically with `bash pose_eval/run_ui.sh` when the Gradio environment is absent.

## What changes when you switch techniques?

- **GVHMR and FlowHMR** estimate the movement from video. This pipeline converts FlowHMR’s SMPL-H hand and body poses to SMPL-X. The same two trained avatars display both motion estimates.
- **Baseline** compares corresponding frames with a fixed starting offset. The stationary gallery uses zero offset.
- **Choreography** allows local timing changes of up to three frames (0.10 s at 30 fps). It accounts for facing direction, centers pose features per dancer and gives full angular credit through 10°.

Both graders use 35% pose embedding similarity, 35% local joint rotation similarity and 30% bone direction similarity. The result measures similarity to the teacher on a 0–100 scale. The color overlay shows bone direction differences only.

## Rebuild on the training machine

From the repository root, activate the existing GauHuman environment with CUDA and the trained avatars available, then run

```bash
python gallery/export.py
```

The default gallery contains the three stationary takes in order (Accurate, Wrong angles, Inaccurate). Each uses the same teacher appearance and the same student appearance, with separate motion estimates for each recording. To export the previous examples use `--presets first_pair group_test`.

To update the included gallery, run `python gallery/export.py --output gallery/stationary/index.html` from the repository root. The default export goes to `gallery/dist/Dance-Gallery.html`. Only the dist folder is ignored. The stationary gallery is part of the checkout. Use `--presets first_pair` to select a single folder under `pose_eval/results/library`. Add `--video` to embed the original 30 fps RGB clips too.

- `export.py` bakes the saved motions, avatar appearances and grading results.
- `viewer.html` provides the controls and page layout.
- `player.js` reconstructs the animation and renders it in WebGL 2.

Playback uses compressed positions, four skinning influences and first-order view-dependent color. It approximates the live renderer. Grading values come directly from the saved run. Use the full app for uploads, dancer selection and new evaluations.
