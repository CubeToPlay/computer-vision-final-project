"""Person masks with SAM 2.1, given GVHMR's person box every --prompt_every frames.

Usage: python sam2_masks.py <prepared_dir> [--model facebook/sam2.1-hiera-large --prompt_every 10]
Writes mask/<frame>.png (0 or 255) next to the frames from prepare_gvhmr.py.

For a dancer picked from a group video, SAM also follows the other dancers, and a pixel stays in the chosen
dancer's mask only if SAM rates it as theirs more than any neighbour's (keeps a neighbour's arm or leg out).
"""
import argparse
import contextlib
import os

import cv2
import numpy as np
import torch
from sam2.sam2_video_predictor import SAM2VideoPredictor


# Drop stray blobs from a mask: keep the largest region and any region at least 10% of its size.
def keep_person(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask

    # Skip label 0, which is the background.
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = 1 + np.where(areas >= 0.1 * areas.max())[0]
    return np.isin(labels, keep).astype(np.uint8)


# Remove the pixels a neighbour wins from the chosen person's mask.
# mine = SAM's scores for the chosen person (H, W)
# neighbours = [(scores (H, W), box x1 y1 x2 y2), ...] for the neighbours in this frame
# Neighbours only compete inside their own box (grown by grow), so a neighbour SAM has lost track of
# can't take pixels anywhere else.
def remove_neighbours(mine, neighbours, grow=0.1):
    mask = mine > 0
    H, W = mask.shape
    for theirs, (x1, y1, x2, y2) in neighbours:
        # Grow the neighbour's box and keep it inside the image.
        gx, gy = grow * (x2 - x1), grow * (y2 - y1)
        x1, y1 = max(0, int(x1 - gx)), max(0, int(y1 - gy))
        x2, y2 = min(W, int(np.ceil(x2 + gx))), min(H, int(np.ceil(y2 + gy)))

        # Inside the box, drop the pixels SAM scores higher for the neighbour.
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] &= ~(theirs[y1:y2, x1:x2] > mine[y1:y2, x1:x2])
    return mask


# Write a mask of the chosen dancer for every prepared frame.
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--model", default="facebook/sam2.1-hiera-large")
    ap.add_argument("--prompt_every", type=int, default=10, help="give SAM the GVHMR box every N frames")
    a = ap.parse_args()

    # Load the frames and the dancer's boxes, and the other dancers' boxes if select_dancer saved them.
    d = np.load(os.path.join(a.data_dir, "gvhmr_smplx.npz"))
    frames, boxes = d["mask_frames"], d["bbx_xyxy"]
    if "others_xyxy" in d.files:
        others, other_ids = d["others_xyxy"], d["others_id"]
    else:
        others, other_ids = np.full((len(boxes), 0, 4), np.nan), np.full((len(boxes), 0), -1)

    # obj = SAM's object number for each neighbour's track ID (1 is the chosen dancer)
    # since = the SAM frame each neighbour was first shown on
    obj, since = {}, {}

    # List the neighbours in a video frame as (track ID, box).
    def neighbours_in(f):
        return [(int(t), b) for b, t in zip(others[f], other_ids[f]) if t >= 0]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = SAM2VideoPredictor.from_pretrained(a.model, device=device)

    # Convert SAM's bfloat16 memory to each new frame's type. On a GPU without bfloat16 maths (older than
    # Ampere), a person first shown to SAM after the first frame would otherwise hit a type mismatch.
    attend = predictor.memory_attention.forward

    def attend_same_type(curr, memory, curr_pos=None, memory_pos=None, **kwargs):
        dtype = (curr[0] if isinstance(curr, list) else curr).dtype
        return attend(curr, memory.to(dtype), curr_pos, None if memory_pos is None else memory_pos.to(dtype), **kwargs)

    predictor.memory_attention.forward = attend_same_type

    # Run SAM in bfloat16 on GPUs that support it (Ampere or newer); older ones run in float32.
    use_bf16 = device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if use_bf16 else contextlib.nullcontext()

    out_dir = os.path.join(a.data_dir, "mask")
    os.makedirs(out_dir, exist_ok=True)
    written, empty, trimmed = 0, [], 0
    with torch.inference_mode(), amp:
        # Show SAM the dancer's box, and each neighbour's box, every prompt_every frames.
        state = predictor.init_state(video_path=os.path.join(a.data_dir, "sam_frames"), offload_video_to_cpu=True)
        for k in range(0, len(frames), a.prompt_every):
            predictor.add_new_points_or_box(state, frame_idx=k, obj_id=1, box=boxes[frames[k]])
            for t, b in neighbours_in(frames[k]):
                obj.setdefault(t, 2 + len(obj))
                since.setdefault(t, k)
                predictor.add_new_points_or_box(state, frame_idx=k, obj_id=obj[t], box=b)

        # Follow everyone through the frames, and save the dancer's mask without the neighbours' pixels.
        # Only neighbours SAM has been shown by this frame compete.
        for k, obj_ids, logits in predictor.propagate_in_video(state):
            mine = logits[obj_ids.index(1), 0].float()
            near = [(logits[obj_ids.index(obj[t]), 0].float(), b)
                    for t, b in neighbours_in(frames[k]) if t in obj and since[t] <= k]
            mask = remove_neighbours(mine, near)
            trimmed += int((mask != (mine > 0)).any())
            mask = keep_person(mask.cpu().numpy().astype(np.uint8))
            if mask.sum() == 0:
                empty.append(int(frames[k]))
            cv2.imwrite(os.path.join(out_dir, f"{int(frames[k]):06d}.png"), mask * 255)
            written += 1

    # Report the masks written and trimmed, and any frames where SAM lost the dancer.
    print(f"Wrote {written} segmentation masks to {out_dir}")
    if obj:
        print(f"SAM also followed {len(obj)} other people; their pixels were taken out of {trimmed} masks.")
    if empty:
        print(f"WARNING: no person found in {len(empty)} frames, e.g. {empty[:5]}")


if __name__ == "__main__":
    main()
