import torch
import smplx
import trimesh

model = smplx.create("models", model_type="smplx", gender="neutral", use_pca=False, num_betas=10, batch_size=1)

def frame_to_vertices(betas, body_pose, global_orient, transl):
    with torch.no_grad():
        out = model(
            betas=torch.tensor(betas, dtype=torch.float32)[None],
            body_pose=torch.tensor(body_pose, dtype=torch.float32).reshape(1, -1),
            global_orient=torch.tensor(global_orient, dtype=torch.float32).reshape(1, 3),
            transl=torch.tensor(transl, dtype=torch.float32).reshape(1, 3),
        )

    return out.vertices[0].numpy()

import torch, numpy as np
from scipy.spatial.transform import Rotation as R

def load_motion(path):
    res = torch.load(path, map_location="cpu")
    g = res["smpl_params_global"]
    return dict(
        body_pose=g["body_pose"].numpy().reshape(-1, 21, 3),
        global_orient=g["global_orient"].numpy(),
        transl=g["transl"].numpy(),
        betas=g["betas"][0].numpy(),
        K=res["K_fullimg"][0].numpy(),
    )