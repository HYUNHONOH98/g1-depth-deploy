"""Convert ROS depth images into the PHP student input tensor."""

import numpy as np
import torch
from torch.nn.functional import interpolate

from deploy.ros_images import raw_depth_image

CAMERA_SHAPE = (60, 106)
POLICY_SHAPE = (1, 1, 58, 87)
DEPTH_CROP = (2, 0, 4, 4)  # top, bottom, left, right on the policy camera raster
NEAR_M = 0.3
FAR_M = 3.0
EMPTY_THRESHOLD_M = 0.15


def decode_image(image) -> np.ndarray:
    """Read a ROS depth image in meters."""
    pixels, meters_per_unit = raw_depth_image(image)
    return pixels.astype(np.float32) * meters_per_unit


def php_tensor(depth_m: np.ndarray) -> np.ndarray:
    """Sample the PHP camera grid and apply its crop, clip, resize and normalization."""
    depth = np.where(np.isfinite(depth_m) & (depth_m > 0), depth_m, FAR_M).astype(np.float32)
    if depth.shape != CAMERA_SHAPE:
        # Sample pixel centers on the PHP raster. Both publishers pass through this step.
        depth = interpolate(torch.from_numpy(depth)[None, None], size=CAMERA_SHAPE, mode="nearest-exact")[0, 0].numpy()

    # Matches the D435i route in Holosoma's DepthShmPlugin for the 106x60 raster.
    top, bottom, left, right = DEPTH_CROP
    cropped = np.clip(depth[top : depth.shape[0] - bottom, left : depth.shape[1] - right], NEAR_M, FAR_M)
    resized = interpolate(
        torch.from_numpy(cropped)[None, None], size=POLICY_SHAPE[-2:], mode="bicubic", align_corners=False, antialias=True
    ).numpy()
    depth = np.where(resized < EMPTY_THRESHOLD_M, FAR_M, np.minimum(resized, FAR_M))
    return (depth - NEAR_M) / (FAR_M - NEAR_M) - np.float32(0.5)
