#Grader errors 
#The grader's details.npz has bone_errors -> highlight color for each SMPL-X joint, matching the grader's skeleton colors

import numpy as np

# Parents of the first 22 SMPL-X joints, as in pose_eval/evaluate_poses_GVHMR.py.
PARENTS = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])

# The tints for 10-20 and over 20 degrees off, as RGB from 0 to 1.
ORANGE, RED = np.array([1.0, 0.71, 0.0]), np.array([1.0, 0.27, 0.0])


# Read the grader's details.npz
# returns the matched student frame numbers and their (pairs, 21) bone errors in degrees
def load_errors(path):
    d = np.load(path)
    return d["student_frames"], d["bone_errors"]


# Give each of the 55 SMPL-X joints the error of the body part it moves.
# A joint moves the bone to its child (the shoulder moves the upper arm), so it takes that bone's error,
# or the worst one if it has several children. End joints (head, feet, wrists) take the bone ending at them.
def joint_errors(bone_errors):
    e = np.zeros(55)
    for j in range(22):
        children = np.flatnonzero(PARENTS == j)
        e[j] = bone_errors[children - 1].max() if len(children) else bone_errors[j - 1]

    # Give the jaw and eyes the head's error, and each hand's finger joints that wrist's error.
    e[22:25], e[25:40], e[40:55] = e[15], e[20], e[21]
    return e


# Turn bone errors into a tint for each joint: none up to 10 deg, orange up to 20, red beyond.
# returns (55, 3) tint colors and (55,) tint strengths
def joint_tints(bone_errors, strength=0.7):
    e = joint_errors(bone_errors)
    rgb = np.where((e > 20)[:, None], RED, ORANGE).astype(np.float32)
    alpha = np.where(e > 10, strength, 0).astype(np.float32)
    return rgb, alpha
