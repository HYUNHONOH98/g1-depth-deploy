"""Shared virtual camera and input contract for training and G1 deployment."""

import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F


RIG_PATH = Path(__file__).with_name("dual_d435.json")


def load_rig(path=RIG_PATH):
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    if (data["schema_version"], data["parent_link"], data["control_hz"]) != (1, "torso_link", 50):
        raise ValueError("Unsupported dual D435 rig")
    if data["input_camera_order"] != ["upper", "lower"] or data["history_offsets_ticks"] != [0, 10, 20, 30, 40]:
        raise ValueError("Expected upper/lower pairs, sampled every 10 control ticks over 40 ticks")
    if data["native_hw"] != [58, 87] or data["input_hw"] != [87, 87]:
        raise ValueError("Unexpected depth raster")
    if not 0 < data["range_m"][0] < data["range_m"][1]:
        raise ValueError("Invalid depth range")
    for name in data["input_camera_order"]:
        cam = data["cameras"][name]
        xyz, quat = cam["xyz_m"], cam["optical_to_torso_wxyz"]
        if len(xyz) != 3 or len(quat) != 4 or not all(map(math.isfinite, (*xyz, *quat))):
            raise ValueError(f"Invalid {name} optical pose")
        if not math.isclose(sum(q*q for q in quat), 1., abs_tol=1e-6):
            raise ValueError(f"Unnormalized {name} optical quaternion")
    return data, hashlib.sha256(raw).hexdigest()


RIG, RIG_SHA256 = load_rig()
CONTROL_HZ = RIG["control_hz"]
FRAME_OFFSETS = tuple(RIG["history_offsets_ticks"])
CAMERA_ORDER = tuple(RIG["input_camera_order"])
INPUT_HW = tuple(RIG["input_hw"])
NATIVE_DEPTH_HW = tuple(RIG["native_hw"])
INPUT_SHAPE = (len(CAMERA_ORDER) * len(FRAME_OFFSETS), *INPUT_HW)
NEAR_M, FAR_M = RIG["range_m"]
FAR_DEPTH = .5


def upright_depth_pair(depth):
    """Pack normalized raw rasters (B, upper/lower, 58, 87) upright."""
    pad = INPUT_HW[0] - NATIVE_DEPTH_HW[0]
    leading, trailing = pad // 2, pad - pad // 2
    upper = torch.rot90(depth[:, 0], RIG["cameras"]["upper"]["upright_quarter_turns_ccw"], (-2, -1))
    return torch.stack((F.pad(upper, (leading, trailing, 0, 0), value=FAR_DEPTH),
                        F.pad(depth[:, 1], (0, 0, leading, trailing), value=FAR_DEPTH)), dim=1)


def prepare_metric_pair(metric):
    """Resize and normalize already rectified *optical-axis* metres, then pack."""
    resized = F.interpolate(metric.clamp(NEAR_M, FAR_M), size=NATIVE_DEPTH_HW,
                            mode="bicubic", align_corners=False, antialias=True)
    normalized = resized.clamp_(NEAR_M, FAR_M).sub_(NEAR_M).div_(FAR_M - NEAR_M).sub_(.5)
    return upright_depth_pair(normalized)
