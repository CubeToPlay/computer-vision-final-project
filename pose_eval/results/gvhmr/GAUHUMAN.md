# Motion and grading results

Start with comparison.mp4. Use the clean teacher_rgb and student_rgb clips for image inputs.
The comparison video is resized and annotated. Its frame numbers index matched pairs.

From this folder, read one student frame with NumPy.

```python
import numpy as np
from gauhuman_io import get_SMPLx, params

motion = dict(np.load("student_smplx.npz", allow_pickle=False))
errors = np.load("details.npz", allow_pickle=False)
pair = 0
frame = int(errors["student_frames"][pair])
smpl_dict = get_SMPLx(motion, frame, "incam")
kwargs = params(motion, frame, "incam")
K = motion["K"][frame]
degrees = dict(zip(errors["angle_names"], errors["angle_errors"][pair]))
```

Use get_SMPLx in place of the SMC motion lookup in a custom reader. For direct SMPL-X calls,
convert kwargs to tensors on the model device. Use neutral SMPL-X with use_pca=False,
flat_hand_mean=False, 10 betas and 10 expression coefficients. Each fullpose is 55 by 3
in axis-angle radians. Wrist joints are 20 and 21. Hands occupy 25:40 and 40:55.
Use the model's returned full_pose for skinning. Never add the hand mean twice.

For original-image projection use incam with identity camera extrinsics and K in pixels.
For another camera use global with the corresponding calibrated world-to-camera transform.
The files contain estimated intrinsics, frame rate and image_size_wh. No measured extrinsics
are supplied. Translation is in meters. The global and incam tracks cover the full clips.

The hands use the default SMPL-X finger pose.
The grader scores wrists but excludes finger articulation. Angle and bone errors have 21
columns in SMPL-X order starting at joint 1. Bone names refer to the child joint.
Match each error row to teacher_frames and student_frames before highlighting.

This is motion input for an SMPL-X avatar. Rendering still requires a compatible trained
avatar and licensed body model. Training from video also needs masks and camera setup.
