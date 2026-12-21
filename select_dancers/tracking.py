"""Find everyone in a video, keep each track ID on one dancer, and build the picked dancer's boxes."""
import contextlib
import shutil
import subprocess

import cv2
import numpy as np

# Detections are rows of [frame, track ID, x1, y1, x2, y2].
# people.jpg shows each track ID as a number, e.g. #3.

# GVHMR works at 30 frames per second.
GVHMR_FPS = 30

# One color per track ID, in OpenCV's blue-green-red order.
TRACK_COLORS = [(66, 135, 245), (245, 130, 48), (60, 180, 75), (230, 25, 75), (145, 30, 180),
                (0, 160, 160), (240, 50, 230), (128, 128, 0), (170, 110, 40), (0, 0, 128)]

# Layout of people.jpg: 1280 px wide, with a 200 x 300 px close-up of each person, six per row.
SHEET_WIDTH = 1280
TILE_WIDTH, TILE_HEIGHT, TILES_PER_ROW = 200, 300, 6


# Give a track ID the same color in every picture and video.
def track_color(track_id):
    return TRACK_COLORS[int(track_id) % len(TRACK_COLORS)]


# Read the frame count, width, height and frame rate of a video.
def video_info(video):
    cap = cv2.VideoCapture(str(video))
    n_frames, width, height = (int(cap.get(prop)) for prop in
                               (cv2.CAP_PROP_FRAME_COUNT, cv2.CAP_PROP_FRAME_WIDTH,
                                cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return n_frames, width, height, fps


# Read one frame of a video as an image.
def read_frame(video, index):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Couldn't read frame {index} of {video}")
    return img


# Calculate the area of one box, or of each box in a table.
def box_area(boxes):
    return (boxes[..., 2] - boxes[..., 0]) * (boxes[..., 3] - boxes[..., 1])


# Measure how much boxes overlap, from 0 (apart) to 1 (the same box).
# Compares one box with many, or two tables pair by pair.
def iou(a, b):
    # Find the rectangle where the boxes overlap.
    x1, y1 = np.maximum(a[..., 0], b[..., 0]), np.maximum(a[..., 1], b[..., 1])
    x2, y2 = np.minimum(a[..., 2], b[..., 2]), np.minimum(a[..., 3], b[..., 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)

    # Divide the shared area by the area both boxes cover. 1e-9 avoids dividing by zero.
    return inter / (box_area(a) + box_area(b) - inter + 1e-9)


# Track every person with YOLO, using the settings of GVHMR's own tracker:
# people only (class 0), at least 50% confidence, one frame at a time.
def track_everyone(video, weights, device="cuda"):
    from ultralytics import YOLO
    detections = []
    results = YOLO(str(weights)).track(str(video), device=device, conf=0.5, classes=0,
                                       verbose=False, stream=True)

    # Store one row per box, skipping frames where nobody was tracked.
    for frame, result in enumerate(results):
        if result.boxes.id is not None:
            ids, boxes = result.boxes.id.int().cpu().numpy(), result.boxes.xyxy.cpu().numpy()
            detections += [[frame, track_id, *box] for track_id, box in zip(ids, boxes)]

    # Keep an empty result as a table with 6 columns.
    return np.array(detections, np.float32).reshape(-1, 6)


# Find each box's largest overlap with another box in the same frame (0 = standing alone).
def max_overlap_per_box(detections):
    overlaps = np.zeros(len(detections))
    for frame in np.unique(detections[:, 0]):
        in_frame = np.flatnonzero(detections[:, 0] == frame)
        for idx in in_frame:
            other_boxes = detections[in_frame[in_frame != idx], 2:]
            overlaps[idx] = iou(detections[idx, 2:], other_boxes).max() if len(other_boxes) else 0.0
    return overlaps


# Summarize each track ID: share of the video, first and last frame, and clearest frame.
# returns the people seen in at least min_share of the video, biggest first (at most 20)
def list_people(detections, n_frames, min_share=0.05):
    overlaps = max_overlap_per_box(detections)
    people = []
    for track_id in np.unique(detections[:, 1]).astype(int):
        theirs = detections[:, 1] == track_id
        rows, overlap, area = detections[theirs], overlaps[theirs], box_area(detections[theirs, 2:])

        # Use their biggest box among the frames where they overlap others least.
        clearest = np.flatnonzero(overlap <= overlap.min() + 0.02)
        best = clearest[np.argmax(area[clearest])]
        people.append(dict(id=int(track_id), share=len(rows) / n_frames, first=int(rows[0, 0]),
                           last=int(rows[-1, 0]), best=int(rows[best, 0]), area=float(area.sum())))

    # Put people who are big and on screen longest first.
    # Drop anyone in under 5% of the video (false detections, passers-by) so people.jpg stays readable.
    people.sort(key=lambda person: -person["area"])
    return [person for person in people if person["share"] >= min_share][:20]


# Choose the frame for people.jpg and SAM: the most people visible at once, standing furthest apart.
def best_group_frame(detections, n_frames):
    track_ids = [person["id"] for person in list_people(detections, n_frames)]
    if not track_ids:
        raise RuntimeError("Nobody was found in the video.")

    # Only consider people seen often enough.
    listed = detections[np.isin(detections[:, 1], track_ids)]
    overlaps, areas = max_overlap_per_box(listed), box_area(listed[:, 2:])

    # Count the people in each frame, their worst overlap and their total box size.
    frames = np.unique(listed[:, 0]).astype(int)
    in_frame = [listed[:, 0] == frame for frame in frames]
    count = np.array([here.sum() for here in in_frame])
    crowd = np.round([overlaps[here].max() for here in in_frame], 2)
    area = np.array([areas[here].sum() for here in in_frame])

    # Rank by most people, then least overlap, then biggest boxes. lexsort uses its last key first.
    return int(frames[np.lexsort((area, -crowd, count))[-1]])


'''
Keep each track ID on one dancer. The tracker matches boxes by position only, so dancers who
cross and overlap can swap IDs. 
SAM 2.1 follows each person by appearance, and each box gets
the ID of the person whose mask is inside it. Boxes SAM can't place get 1000 + their old ID.
'''
def fix_id_switches_with_sam(video, detections, ref_frame, work_dir, stride=3, max_frames=450):
    from scipy.optimize import linear_sum_assignment

    # Look at every 3rd frame, at most 450 in total, since SAM keeps them all in memory.
    # The frames always include the group frame.
    n_frames = video_info(video)[0]
    stride = max(stride, int(np.ceil(n_frames / max_frames)))
    sam_frames = np.arange(ref_frame % stride, n_frames, stride)

    # Follow the people in the group frame.
    ref_detections = detections[detections[:, 0] == ref_frame]
    track_ids = ref_detections[:, 1].astype(int)
    masks, scale = sam_masks(video, sam_frames, ref_frame, ref_detections, work_dir)
    mask_area = np.maximum(masks.sum((2, 3)), 1)

    # Start with every box unplaced.
    fixed = detections.copy()
    fixed[:, 1] = 1000 + detections[:, 1]
    for frame in np.unique(detections[:, 0]).astype(int):
        # Measure how much of each person's mask falls inside each box, on the nearest frame SAM saw.
        sam_idx = np.abs(sam_frames - frame).argmin()
        in_frame = np.flatnonzero(detections[:, 0] == frame)
        share_in_box = np.zeros((len(in_frame), len(track_ids)))
        for row, idx in enumerate(in_frame):
            x1, y1, x2, y2 = np.clip(np.round(detections[idx, 2:] / scale), 0, None).astype(int)
            share_in_box[row] = masks[sam_idx, :, y1:y2, x1:x2].sum((1, 2)) / mask_area[sam_idx]

        # Match boxes to people one to one. A box takes a person's ID if most of their mask is inside it.
        for row, person in zip(*linear_sum_assignment(-share_in_box)):
            if share_in_box[row, person] > 0.5:
                fixed[in_frame[row], 1] = track_ids[person]
    return fixed


# Follow each person in the group frame with SAM 2.1 and return their masks on each SAM frame.
# returns masks (frame, person, y, x) about 270 px high, and how many times smaller than the video they are
def sam_masks(video, sam_frames, ref_frame, ref_detections, work_dir,
              model="facebook/sam2.1-hiera-large"):
    import torch
    from sam2.sam2_video_predictor import SAM2VideoPredictor

    # Save the frames as JPEGs, which SAM reads from a folder.
    _, width, height, _ = video_info(video)
    save_frames(video, sam_frames, work_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    predictor = SAM2VideoPredictor.from_pretrained(model, device=device)

    # Convert SAM's bfloat16 memory to each new frame's type.
    # GPUs before Ampere (e.g. Colab's T4) work in float32 and crash on the mismatch.
    attend = predictor.memory_attention.forward

    def attend_same_type(curr, memory, curr_pos=None, memory_pos=None, **kwargs):
        dtype = (curr[0] if isinstance(curr, list) else curr).dtype
        memory_pos = None if memory_pos is None else memory_pos.to(dtype)
        return attend(curr, memory.to(dtype), curr_pos, memory_pos, **kwargs)

    predictor.memory_attention.forward = attend_same_type

    # Run SAM in bfloat16 on newer GPUs (Ampere and later) for speed.
    bf16 = device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    amp = torch.autocast("cuda", dtype=torch.bfloat16) if bf16 else contextlib.nullcontext()

    # Keep the masks about 270 px high to save memory.
    scale = max(1, height // 270)
    track_ids = list(ref_detections[:, 1].astype(int))
    masks = np.zeros((len(sam_frames), len(track_ids), height // scale, width // scale), bool)
    sam_ref = int(np.flatnonzero(sam_frames == ref_frame)[0])
    with torch.inference_mode(), amp:
        # Tell SAM which box on the group frame is which person.
        state = predictor.init_state(video_path=str(work_dir), offload_video_to_cpu=True)
        for track_id, det in zip(track_ids, ref_detections):
            predictor.add_new_points_or_box(state, frame_idx=sam_ref, obj_id=int(track_id), box=det[2:])

        # Follow everyone forwards from the group frame, then backwards.
        for reverse in (False, True):
            for sam_idx, obj_ids, logits in predictor.propagate_in_video(
                    state, start_frame_idx=sam_ref, reverse=reverse):
                for j, obj_id in enumerate(obj_ids):
                    mask = (logits[j, 0] > 0).float()[None, None]
                    small = torch.nn.functional.interpolate(mask, size=masks.shape[2:], mode="area")
                    masks[sam_idx, track_ids.index(obj_id)] = small[0, 0].cpu().numpy() > 0.5

    # Delete the saved frames.
    shutil.rmtree(work_dir, ignore_errors=True)
    return masks, scale


# Save the given frames as 00000.jpg, 00001.jpg, ... in an emptied folder.
# Reading the video straight through is faster than jumping to each frame.
def save_frames(video, frames, folder):
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    cap = cv2.VideoCapture(str(video))
    for frame in range(frames[-1] + 1):
        ok, img = cap.read()
        if ok and frame in frames:
            cv2.imwrite(str(folder / f"{np.searchsorted(frames, frame):05d}.jpg"), img)
    cap.release()


# Draw white text on a colored box, kept inside the image.
def draw_label(img, text, x, y, bg, scale=1.0):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x, y = int(max(0, x)), int(max(th + base + 4, y))
    cv2.rectangle(img, (x, y - th - base - 6), (x + tw + 8, y), bg, -1)
    cv2.putText(img, text, (x + 4, y - base - 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2,
                cv2.LINE_AA)


# Save people.jpg: the group frame with everyone's track IDs on top, a close-up of each person below.
# returns the people list, which find prints
def save_dancer_ids(video, detections, out_jpg, ref_frame):
    n_frames, width, height, _ = video_info(video)
    people = list_people(detections, n_frames)

    # Draw numbered boxes and the time on the group frame, resized to 1280 px wide.
    top = read_frame(video, ref_frame)
    for det in detections[detections[:, 0] == ref_frame]:
        cv2.rectangle(top, (int(det[2]), int(det[3])), (int(det[4]), int(det[5])), track_color(det[1]), 3)
        draw_label(top, f"#{int(det[1])}", det[2], det[3], track_color(det[1]), 1.1 * width / 1280)
    draw_label(top, f"{ref_frame / GVHMR_FPS:.1f} s", 8, 8 + 40 * height / 720, (40, 40, 40), height / 600)
    top = cv2.resize(top, (SHEET_WIDTH, round(height * SHEET_WIDTH / width)))

    # Take each close-up from the group frame if the person is in it, since a track ID can move to
    # another dancer later. Otherwise use their clearest frame.
    blank = np.full((TILE_HEIGHT, TILE_WIDTH, 3), 30, np.uint8)
    tiles = []
    for person in people:
        theirs = detections[:, 1] == person["id"]
        when = ref_frame if (theirs & (detections[:, 0] == ref_frame)).any() else person["best"]
        x1, y1, x2, y2 = detections[theirs & (detections[:, 0] == when)][0, 2:]

        # Crop with 10% padding and fit it into the tile, leaving 40 px for the text below.
        pad = 0.1 * (y2 - y1)
        img = read_frame(video, when)
        crop = img[max(0, int(y1 - pad)):int(y2 + pad), max(0, int(x1 - pad)):int(x2 + pad)]
        zoom = min((TILE_HEIGHT - 40) / crop.shape[0], TILE_WIDTH / crop.shape[1])
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * zoom)), max(1, int(crop.shape[0] * zoom))))

        # Center the crop in the tile and add the person's number and share of the video.
        tile = blank.copy()
        x0 = (TILE_WIDTH - crop.shape[1]) // 2
        tile[:crop.shape[0], x0:x0 + crop.shape[1]] = crop
        draw_label(tile, f"#{person['id']}", 0, 32, track_color(person["id"]), 0.9)
        cv2.putText(tile, f"in {person['share']:.0%} of video", (6, TILE_HEIGHT - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(tile)

    # Arrange six tiles per row, fill the last row with blanks, and add side borders up to 1280 px.
    tiles += [blank] * (-len(tiles) % TILES_PER_ROW)
    grid = np.vstack([np.hstack(tiles[i:i + TILES_PER_ROW]) for i in range(0, len(tiles), TILES_PER_ROW)])
    side = (SHEET_WIDTH - TILES_PER_ROW * TILE_WIDTH) // 2
    grid = cv2.copyMakeBorder(grid, 0, 0, side, side, cv2.BORDER_CONSTANT, value=(30, 30, 30))

    # Save the group frame above the close-ups.
    cv2.imwrite(str(out_jpg), np.vstack([top, grid]), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return people


# Convert typed numbers such as "3, 8" into a list of track IDs.
# A dancer has two IDs when the tracker lost them and gave them a new one.
def parse_track_ids(text):
    try:
        return [int(token) for token in text.replace(",", " ").split()]
    except ValueError:
        raise ValueError(f"Couldn't read {text!r}. Write a number like 3, or several like 3, 8.") from None


# Average every 5 values, repeating the ends, like GVHMR's moving_average_smooth.
def moving_average(x, window=5):
    pad = window // 2
    x = np.pad(x, ((pad, pad), (0, 0)), mode="edge")
    return np.stack([np.convolve(x[:, j], np.ones(window) / window, mode="valid")
                     for j in range(x.shape[1])], 1)


# Build the dancer's box in every frame, the way GVHMR builds boxes for the person it picks itself.
# returns the boxes, and seen, which marks the frames where the dancer was found
def dancer_boxes(detections, track_ids, n_frames, max_gap=15):
    mine = detections[np.isin(detections[:, 1], track_ids)]
    if len(mine) == 0:
        raise ValueError(f"Nobody has number(s) {track_ids}. Use the numbers in people.jpg.")

    # Keep one box per frame. When two of the dancer's IDs share a frame, keep the box that continues
    # the previous one (on the first frame, the biggest).
    dancer_xyxy, found, last_box = np.zeros((n_frames, 4), np.float32), np.zeros(n_frames, bool), None
    for frame in np.unique(mine[:, 0]).astype(int):
        candidates = mine[mine[:, 0] == frame, 2:]
        best = np.argmax(iou(last_box, candidates) if last_box is not None else box_area(candidates))
        dancer_xyxy[frame] = last_box = candidates[best]
        found[frame] = True

    # Fill missing frames with a straight line between the boxes around them, then smooth twice.
    frames = np.arange(n_frames)
    dancer_xyxy = np.stack([np.interp(frames, frames[found], dancer_xyxy[found, j]) for j in range(4)], 1)
    dancer_xyxy = moving_average(moving_average(dancer_xyxy)).astype(np.float32)

    # Count gaps of up to max_gap frames (0.5 s) as seen. -1 and n_frames let gaps at the very start
    # and end count too.
    seen = found.copy()
    found_frames = np.concatenate([[-1], np.flatnonzero(found), [n_frames]])
    for last_found, next_found in zip(found_frames[:-1], found_frames[1:]):
        if next_found - last_found - 1 <= max_gap:
            seen[max(last_found, 0):next_found] = True
    return dancer_xyxy, seen


# Collect everyone else's boxes, which the GauHuman stage cuts out of the dancer's masks.
# returns boxes (n_frames, K, 4) and track IDs (n_frames, K), with empty slots NaN and -1
def neighbour_boxes(detections, track_ids, dancer_xyxy, same_person=0.7):
    n_frames = len(dancer_xyxy)

    # Leave out boxes that nearly match the dancer's own, which are the dancer under an untyped ID.
    others = detections[~np.isin(detections[:, 1], track_ids)]
    others = others[iou(dancer_xyxy[others[:, 0].astype(int)], others[:, 2:]) < same_person]

    # Give each frame as many slots as the busiest frame needs.
    frames = others[:, 0].astype(int)
    per_frame = max(1, np.bincount(frames, minlength=n_frames).max())
    others_xyxy = np.full((n_frames, per_frame, 4), np.nan, np.float32)
    others_id = np.full((n_frames, per_frame), -1, np.int32)
    filled = np.zeros(n_frames, int)
    for frame, det in zip(frames, others):
        others_xyxy[frame, filled[frame]], others_id[frame, filled[frame]] = det[2:], det[1]
        filled[frame] += 1
    return others_xyxy, others_id


# Write a copy of the video, width px wide, with draw(img, frame) and the time on each frame.
# ffmpeg writes H.264, which plays in QuickTime and browsers, unlike OpenCV's own MP4 output.
def write_annotated_video(video, draw, out_mp4, width=640):
    _, src_width, src_height, _ = video_info(video)

    # Round the height to an even number, which H.264 requires.
    size = (width, round(src_height * width / src_width) // 2 * 2)
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{size[0]}x{size[1]}",
         "-r", str(GVHMR_FPS), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "26",
         "-pix_fmt", "yuv420p", str(out_mp4)], stdin=subprocess.PIPE)

    # Draw on each frame and send it to ffmpeg.
    cap, frame = cv2.VideoCapture(str(video)), 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        draw(img, frame)
        draw_label(img, f"{frame / GVHMR_FPS:.1f} s", 8, 8 + 40 * src_height / 720, (40, 40, 40),
                   src_height / 600)
        ffmpeg.stdin.write(cv2.resize(img, size).tobytes())
        frame += 1

    # Release the video and check that ffmpeg finished.
    cap.release()
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise RuntimeError(f"ffmpeg couldn't write {out_mp4}")


# Write everyone.mp4: every box with its track ID, to spot an ID jumping to another dancer.
def write_everyone_video(video, detections, out_mp4):
    def draw(img, frame):
        for det in detections[detections[:, 0] == frame]:
            cv2.rectangle(img, (int(det[2]), int(det[3])), (int(det[4]), int(det[5])), track_color(det[1]),
                          max(2, img.shape[0] // 240))
            draw_label(img, f"#{int(det[1])}", det[2], det[3], track_color(det[1]), img.shape[0] / 600)
    write_annotated_video(video, draw, out_mp4)


# Write picked.mp4: the Teacher and Student boxes, gray with "(not seen)" where the dancer wasn't found.
# role_boxes = {"Teacher": (dancer_xyxy, seen), ...}
def write_picked_video(video, role_boxes, out_mp4):
    def draw(img, frame):
        for slot, (role, (dancer_xyxy, seen)) in enumerate(role_boxes.items()):
            x1, y1, x2, y2 = dancer_xyxy[frame].astype(int)
            box_color = TRACK_COLORS[slot] if seen[frame] else (150, 150, 150)
            cv2.rectangle(img, (x1, y1), (x2, y2), box_color, max(2, img.shape[0] // 240))
            draw_label(img, role if seen[frame] else f"{role} (not seen)", x1, y1, box_color,
                       img.shape[0] / 600)
    write_annotated_video(video, draw, out_mp4)
