"""Record synchronized dual views without duplicating raw USB depth streams."""

from contextlib import nullcontext

import numpy as np

from deploy.dual_contract import CAMERA_ORDER, CONTROL_HZ, FAR_M, FRAME_OFFSETS, NATIVE_DEPTH_HW, NEAR_M, RIG, RIG_SHA256
from deploy.dual_policy import DualD435Policy
from deploy.trace_policy import RecordedDepthPolicy


TRACE_DEPTH_HZ = 10


def native_pair(depth):
    """Unpack the current network pair to the optical raster for replay."""
    height = NATIVE_DEPTH_HW[0]
    start = (depth.shape[-1] - height) // 2
    upper = np.rot90(depth[0, 0, :, start:start + height], -1)
    lower = depth[0, 1, start:start + height, :]
    return np.stack((upper, lower)).astype(np.float16)


class RecordedDualD435Policy(RecordedDepthPolicy, DualD435Policy):
    def _trace_camera_capture(self):
        return nullcontext()

    def _trace_imu_frame(self, source):
        return self.imu_frame

    def _trace_camera_metadata(self):
        k = RIG["intrinsics"]
        normalized = [k["fx"] / k["width"], k["fy"] / k["height"],
                      k["cx"] / k["width"], k["cy"] / k["height"]]
        cameras = {}
        for index, name in enumerate(CAMERA_ORDER):
            cam = RIG["cameras"][name]
            cameras[name] = {
                "parent_link": RIG["parent_link"], "offset_m": cam["xyz_m"],
                "optical_to_torso_wxyz": cam["optical_to_torso_wxyz"],
                "raster_hw": [k["height"], k["width"]], "crop_tblr": [0, 0, 0, 0],
                "normalized_intrinsics": normalized, "near_m": NEAR_M, "far_m": FAR_M,
                "policy_channel": index,
            }
        return {
            "cameras": cameras, "rig_sha256": RIG_SHA256, "policy_depth_hz": TRACE_DEPTH_HZ,
            "policy_depth_layout": "sparse_current_native_pair", "history_offsets_ticks": FRAME_OFFSETS,
            "control_input": "wireless_buttons" if self.wireless_buttons else self.config.task.state_input,
        }

    def _trace_depth_field(self):
        return ("policy_depth", "f2", (2, *NATIVE_DEPTH_HW))

    def _trace_policy_depth(self, depth):
        sample = self._index % (CONTROL_HZ // TRACE_DEPTH_HZ) == 0
        self._record(policy_depth=native_pair(depth) if sample else np.nan)
