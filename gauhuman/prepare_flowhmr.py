"""Turn one FlowHMR motion file from the grader (<role>_smplx.npz, saved next to <role>_rgb.mp4) into GauHuman data.

Run from the GauHuman checkout (run_gauhuman.py does this):
    python ../prepare_flowhmr.py <motion.npz> <video> <out_dir> [--start N --end N --n_train 100 --n_test 30
                                                                 --scale 1.0]

Does what prepare_gvhmr.py does, for the grader's run_pipeline.py --model flowhmr: picks the frames, saves them
as images, and packs the camera, SMPL-X fits (fingers included) and person boxes into gvhmr_smplx.npz.
FlowHMR saves no person boxes, so they come from the body fit drawn on the image.
"""
import argparse
import os
import sys

import numpy as np

from prepare_gvhmr import frame_range, save, split, video_info


# Split the grader's 55-joint SMPL-X poses into the parts GauHuman's loader reads.
# space = "incam" (camera coordinates, for training) or "global" (world coordinates, for render_together.py)
def read_motion(motion, space):
    pose = motion[space + "_fullpose"]
    n = len(pose)
    fits = dict(global_orient=pose[:, 0], body_pose=pose[:, 1:22].reshape(n, 63),
                left_hand_pose=pose[:, 25:40].reshape(n, 45), right_hand_pose=pose[:, 40:55].reshape(n, 45),
                betas=motion[space + "_betas"], transl=motion[space + "_transl"])
    return {k: v.astype(np.float32) for k, v in fits.items()}


# Draw the body fit on the image to find the person's box in every frame.
# Each side is moved out by 5% of the box's height, for hair, loose clothes and FlowHMR's approximate camera.
def body_boxes(fits, K, width, height):
    # Load GauHuman's SMPL-X model from the GauHuman checkout this runs in.
    sys.path.insert(0, os.getcwd())
    from scene.gvhmr_reader import hands, run_smplx, smplx_model, smplx_params

    model, boxes = smplx_model(), []
    for f in range(len(fits["transl"])):
        p = smplx_params(fits["global_orient"][f], fits["body_pose"][f], fits["betas"][f], fits["transl"][f],
                         **hands(fits, f))
        uv = run_smplx(model, p)[0] @ K.T
        uv = uv[:, :2] / uv[:, 2:]
        boxes.append([*uv.min(0), *uv.max(0)])
    boxes = np.array(boxes)
    pad = 0.05 * (boxes[:, 3] - boxes[:, 1])
    boxes += np.stack([-pad, -pad, pad, pad], axis=1)
    return np.clip(boxes, 0, [width, height, width, height]).astype(np.float32)


# Save the frames GauHuman trains and tests on, and pack FlowHMR's camera, fits and boxes into gvhmr_smplx.npz.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("motion", help="<role>_smplx.npz from the grader's FlowHMR results")
    ap.add_argument("video", help="<role>_rgb.mp4 saved next to it")
    ap.add_argument("out_dir")
    ap.add_argument("--start", type=int, default=-1, help="first frame to use (-1: automatic)")
    ap.add_argument("--end", type=int, default=-1, help="last frame to use (-1: automatic)")
    ap.add_argument("--n_train", type=int, default=100)
    ap.add_argument("--n_test", type=int, default=30)
    ap.add_argument("--scale", type=float, default=1.0, help="image scale used for training")
    a = ap.parse_args()

    # Load FlowHMR's camera-space fits and its fixed camera.
    motion = np.load(a.motion, allow_pickle=False)
    fits = read_motion(motion, "incam")
    K = motion["K"][0].astype(np.float32)

    # Stop unless the video has the motion's frame count and size.
    n, W, H = video_info(a.video)
    if n != len(fits["transl"]) or [W, H] != list(motion["image_size_wh"]):
        raise ValueError(f"The video has {n} frames at {W}x{H}, the motion {len(fits['transl'])} frames at "
                         f"{motion['image_size_wh'][0]}x{motion['image_size_wh'][1]}. "
                         "Use the _rgb video the grader saved next to the motion.")

    # Find the person's box in every frame, and pick the frames.
    bbx = body_boxes(fits, K, W, H)
    start, end = frame_range(bbx, W, H, a.start, a.end)
    train, test = split(np.arange(start, end + 1), a.n_train, a.n_test)

    # Save the frames with FlowHMR's camera, fits and boxes.
    save(a.out_dir, a.video, train, test, frame_ids=np.arange(n), K=K, scale=np.float32(a.scale), width=W, height=H,
         bbx_xyxy=bbx, **fits)
    print(f"Video: {n} frames, {W}x{H}. Using frames {start}-{end} "
          f"({'automatic: whole body in frame' if (a.start, a.end) == (-1, -1) else 'your choice'}).")
    if "camera_fit_px" in motion:
        print(f"FlowHMR's camera fit is off by about {float(motion['camera_fit_px']):.0f} px; "
              "check.png shows how well the body lines up.")
    print(f"{len(train)} training frames, {len(test)} held-out test frames -> {a.out_dir}")


if __name__ == "__main__":
    main()
