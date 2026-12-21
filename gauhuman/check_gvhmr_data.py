"""Check that the masks and GVHMR body fits line up. Run from the GauHuman checkout:
    python ../check_gvhmr_data.py <prepared_dir> <overlay.png>
Overlay: green = mask, red dots = body fit. Top row: frames spread over the clip; bottom row: the 4 worst.
"""
import os
import sys

import cv2
import numpy as np

# Load GauHuman's modules (scene/, utils/) from the GauHuman checkout this runs in.
sys.path.insert(0, os.getcwd())
from scene.gvhmr_reader import read_cameras, smplx_model  # noqa: E402


# Project the posed body into the image.
# returns its silhouette (h, w) and each vertex's pixel position
def silhouette(xyz, K, faces, h, w):
    uv = xyz @ K.T
    uv = (uv[:, :2] / uv[:, 2:]).round().astype(np.int32)

    # Fill every triangle of the body mesh.
    sil = np.zeros((h, w), np.uint8)
    for tri in uv[faces]:
        cv2.fillConvexPoly(sil, tri, 1)
    return sil.astype(bool), uv


# Draw one overlay tile: the mask in green, the body fit as red dots, and a label.
def tile(img, mask, uv, label):
    # Shade the mask green and mark every 12th body vertex with a red dot.
    out = img.copy()
    out[mask] = (0.5 * out[mask] + 0.5 * np.array([0, 200, 0])).astype(np.uint8)
    for u, v in uv[::12]:
        cv2.circle(out, (int(u), int(v)), 1, (0, 0, 255), -1)

    # Shrink it to 480 px wide and write the label in the corner.
    out = cv2.resize(out, (480, int(480 * img.shape[0] / img.shape[1])))
    cv2.putText(out, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return out


# Measure how well the masks and body fits agree, warn if they don't, and save the overlay.
def main():
    # Load the prepared frames with their masks and body fits.
    data_dir, out_png = sys.argv[1], sys.argv[2]
    d = np.load(os.path.join(data_dir, "gvhmr_smplx.npz"))
    frames = d["mask_frames"]
    faces = smplx_model().faces.astype(np.int64)
    cams = read_cameras(data_dir, frames, white_background=False)

    # For each frame, measure how much of the body is inside the mask and how much of the mask the body covers.
    rows = []
    for c in cams:
        mask = np.array(c.bkgd_mask) > 127
        sil, uv = silhouette(c.world_vertex, c.K, faces, c.height, c.width)
        body_in_mask = (sil & mask).sum() / max(sil.sum(), 1)
        mask_covered = (sil & mask).sum() / max(mask.sum(), 1)
        rows.append((int(c.pose_id), body_in_mask, mask_covered, mask, uv))

    # Print the averages and the worst frames, and warn when either share is low.
    inside = np.array([r[1] for r in rows])
    covered = np.array([r[2] for r in rows])
    print(f"Body inside segmentation mask: average {inside.mean():.0%} (worst {inside.min():.0%})")
    print(f"Segmentation mask covered by body: average {covered.mean():.0%} (worst {covered.min():.0%})")
    worst = np.argsort(inside + covered)[:4]
    print("Worst frames:", ", ".join(f"{rows[i][0]} ({inside[i]:.0%} / {covered[i]:.0%})" for i in worst))
    if inside.mean() < 0.85:
        print("WARNING: much of the body falls outside the segmentation masks. Check the overlay: either they miss "
              "body parts or the GVHMR fit is off.")
    if covered.mean() < 0.6:
        print("WARNING: the segmentation masks are much bigger than the body. They may include objects or other people.")

    # Save 4 frames spread over the clip on top, and the 4 worst below.
    picks = list(np.linspace(0, len(rows) - 1, 4).round().astype(int)) + list(worst)
    tiles = []
    for i in picks:
        fid, a, b, mask, uv = rows[i]
        img = cv2.imread(os.path.join(data_dir, "images", f"{fid:06d}.jpg"))
        img = cv2.resize(img, (mask.shape[1], mask.shape[0]))
        tiles.append(tile(img, mask, uv, f"frame {fid}: {a:.0%} / {b:.0%}"))
    grid = np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])])
    cv2.imwrite(out_png, grid)
    print("Overlay saved to", out_png, "(top: spread over the clip, bottom: worst frames)")


if __name__ == "__main__":
    main()
