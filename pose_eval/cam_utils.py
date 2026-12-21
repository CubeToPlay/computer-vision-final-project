import argparse, sys, os, csv, json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import cv2
from scipy.spatial.transform import Rotation

# Project 3D camera-space joints onto the original 2D video.

def project(j, K):

    K = np.asarray(K) # cam intrinsic matrix
    if K.ndim == 2:
        K = K[None]

    projected = j @ K.transpose(0, 2, 1)
    xy = projected[..., :2] / np.maximum(
        projected[..., 2:],
        1e-8
    )
    xy[j[..., 2] <= 0] = np.nan
    return xy
