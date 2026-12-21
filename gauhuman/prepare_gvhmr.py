"""Turn one GVHMR output folder (hmr4d_results.pt, 0_input_video.mp4, preprocess/bbx.pt) into GauHuman data.

Usage: python prepare_gvhmr.py <gvhmr_dir> <out_dir> [--start N --end N --n_train 100 --n_test 30 --scale 1.0
                                                     --max_overlap 0.15]

Picks training frames (and held-out test frames between them) where the whole body is in view, saves them
as images, and packs GVHMR's camera, SMPL-X fits and person boxes into gvhmr_smplx.npz. For a dancer picked
from a group video (select_dancer), frames where they weren't found or someone overlaps them are left out.
"""
import argparse
import os

import cv2
import numpy as np
import torch


# Find the longest run of frames whose person box stays inside the image (whole body visible).
# seen (from select_dancer) also leaves out frames where the person wasn't found, e.g. before they walk in.
# returns the first and last frame of the run
def usable_range(bbx, width, height, seen=None, margin=2):
    x1, y1, x2, y2 = bbx.T
    ok = (x1 > margin) & (y1 > margin) & (x2 < width - margin) & (y2 < height - margin)
    if seen is not None:
        ok &= seen

    # Go through the frames, remembering the longest run so far. The extra False ends the last run.
    best, start = (0, -1), None
    for i, inside in enumerate(list(ok) + [False]):
        if inside and start is None:
            start = i
        elif not inside and start is not None:
            if i - start > best[1] - best[0] + 1:
                best = (start, i - 1)
            start = None
    return best


# Measure, per frame, the biggest share of the person's box that one other person's box covers (0: nobody near).
# others = (frames, K, 4) boxes, with empty slots NaN
def overlap_with_others(bbx, others):
    area = (bbx[:, 2] - bbx[:, 0]) * (bbx[:, 3] - bbx[:, 1])
    w = np.minimum(bbx[:, None, 2], others[..., 2]) - np.maximum(bbx[:, None, 0], others[..., 0])
    h = np.minimum(bbx[:, None, 3], others[..., 3]) - np.maximum(bbx[:, None, 1], others[..., 1])

    # Count empty slots as no overlap.
    inter = np.nan_to_num(np.clip(w, 0, None) * np.clip(h, 0, None))
    return inter.max(1) / np.maximum(area, 1)


# Spread the training frames evenly over the usable frames, and hold out test frames halfway between them.
def split(frames, n_train, n_test):
    pick = np.unique(np.linspace(0, len(frames) - 1, n_train).round().astype(int))

    # Use at most n_test of the halfway frames, spread evenly.
    mids = np.setdiff1d((pick[:-1] + pick[1:]) // 2, pick)
    test = np.unique(mids[np.linspace(0, len(mids) - 1, min(n_test, len(mids))).round().astype(int)])
    return frames[pick], frames[test]


def video_info(video):
    cap = cv2.VideoCapture(video)
    info = [int(cap.get(p)) for p in (cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
    cap.release()
    return info


# Use the longest stretch with the whole body in view, unless --start or --end are given.
def frame_range(bbx, width, height, start=-1, end=-1, seen=None):
    auto = usable_range(bbx, width, height, seen)
    first = start if start >= 0 else auto[0]
    last = end if end >= 0 else auto[1]

    # Stop if fewer than 50 frames are left, saying whether the chosen frames are too few or the body is cut off.
    count = max(0, last - first + 1)
    if count < 50 and start >= 0 and end >= 0:
        raise ValueError(f"--start {first} --end {last} gives only {count} frames; GauHuman needs at least 50.")
    if count < 50:
        raise ValueError(f"The dancer is fully in view in only {count} frames in a row; GauHuman needs at least 50. "
                         "Film the whole body, head to feet, or pass --start and --end to use frames where part "
                         "of it is cut off.")
    return first, last


def save(out_dir, video, train, test, **arrays):
    # Save each chosen frame twice: named by frame number for GauHuman, and numbered 0, 1, 2, ... for SAM.
    needed = np.union1d(train, test)
    img_dir, sam_dir = os.path.join(out_dir, "images"), os.path.join(out_dir, "sam_frames")
    for d in (img_dir, sam_dir, os.path.join(out_dir, "mask")):
        os.makedirs(d, exist_ok=True)
    wanted = {int(f): k for k, f in enumerate(needed)}
    cap = cv2.VideoCapture(video)
    for fid in range(int(needed[-1]) + 1):
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Could not read frame {fid} of {video}")
        if fid in wanted:
            cv2.imwrite(os.path.join(img_dir, f"{fid:06d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            cv2.imwrite(os.path.join(sam_dir, f"{wanted[fid]:05d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    cap.release()

    # Pack the camera, the fits, the boxes and the chosen frames into gvhmr_smplx.npz.
    np.savez(os.path.join(out_dir, "gvhmr_smplx.npz"), train_ids=train, test_ids=test, mask_frames=needed, **arrays)


# Save the frames GauHuman trains and tests on, and pack GVHMR's camera, fits and boxes into gvhmr_smplx.npz.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gvhmr_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--start", type=int, default=-1, help="first frame to use (-1: automatic)")
    ap.add_argument("--end", type=int, default=-1, help="last frame to use (-1: automatic)")
    ap.add_argument("--n_train", type=int, default=100)
    ap.add_argument("--n_test", type=int, default=30)
    ap.add_argument("--scale", type=float, default=1.0, help="image scale used for training")
    ap.add_argument("--max_overlap", type=float, default=0.15,
                    help="skip frames where someone else's box covers more than this share of the person's box")
    a = ap.parse_args()

    # Load GVHMR's fits and camera, and the person's boxes. seen and others_xyxy only come from select_dancer.
    res = torch.load(os.path.join(a.gvhmr_dir, "hmr4d_results.pt"), map_location="cpu", weights_only=True)
    boxes = torch.load(os.path.join(a.gvhmr_dir, "preprocess", "bbx.pt"), map_location="cpu", weights_only=True)
    bbx = boxes["bbx_xyxy"].numpy()
    seen = boxes["seen"].numpy() if "seen" in boxes else None
    others = boxes["others_xyxy"].numpy() if "others_xyxy" in boxes else None
    fits = {k: v.numpy().astype(np.float32) for k, v in res["smpl_params_incam"].items()}
    K = res["K_fullimg"][0].numpy().astype(np.float32)

    # Stop unless the video, the boxes and the fits have the same number of frames.
    video = os.path.join(a.gvhmr_dir, "0_input_video.mp4")
    n, W, H = video_info(video)
    if not (n == len(bbx) == len(fits["transl"])):
        raise ValueError(f"Frame counts differ: video {n}, boxes {len(bbx)}, fits {len(fits['transl'])}. "
                         "Use GVHMR's own 0_input_video.mp4.")
    start, end = frame_range(bbx, W, H, a.start, a.end, seen)
    usable = np.arange(start, end + 1)

    # Leave out frames where another dancer overlaps this one.
    if others is not None:
        usable = usable[overlap_with_others(bbx, others)[usable] <= a.max_overlap]
        print(f"{end - start + 1 - len(usable)} of {end - start + 1} frames left out: someone else covers more "
              f"than {a.max_overlap:.0%} of the person's box.")
        if len(usable) < 50:
            raise ValueError(f"Only {len(usable)} frames have nobody overlapping the person. Raise --max-overlap, "
                             "or use a clip where the dancers stand further apart.")
    train, test = split(usable, a.n_train, a.n_test)

    save(a.out_dir, video, train, test, frame_ids=np.arange(n), K=K, scale=np.float32(a.scale), width=W, height=H,
         bbx_xyxy=bbx.astype(np.float32),
         **({} if others is None else dict(others_xyxy=others.astype(np.float32),
                                           others_id=boxes["others_id"].numpy().astype(np.int32))),
         **fits)
    print(f"Video: {n} frames, {W}x{H}. Using frames {start}-{end} "
          f"({'automatic: whole body in frame' if (a.start, a.end) == (-1, -1) else 'your choice'}).")
    print(f"{len(train)} training frames, {len(test)} held-out test frames -> {a.out_dir}")


if __name__ == "__main__":
    main()
