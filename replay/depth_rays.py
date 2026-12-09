"""Project recorded PHP depth onto rays in a torso-mounted optical frame."""

import numpy as np
from scipy.spatial.transform import Rotation


class DepthRays:
    def __init__(self, metadata):
        if metadata is None:
            metadata, self.orientation = _legacy_camera()
        else:
            optical_in_torso = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
            self.orientation = Rotation.from_euler("xyz", metadata["rpy_deg"], degrees=True).as_matrix() @ optical_in_torso
        self.parent_link = metadata["parent_link"]
        self.offset = np.asarray(metadata["offset_m"])
        self.raster_hw = metadata["raster_hw"]
        self.crop = metadata["crop_tblr"]
        self.near = metadata["near_m"]
        self.far = metadata["far_m"]
        focal = 0.5 / np.tan(np.deg2rad(metadata["fov_deg"]) / 2)
        self.fallback = np.array([*focal, 0.5, 0.5])

    def calibration(self, frame):
        values = np.asarray(frame.get("camera_intrinsics", (0., 0., 0., 0.)))
        valid = np.isfinite(values).all() and np.all(values[:2] > 0)
        return (values, "ROS CameraInfo") if valid else (self.fallback, "D435i preset")

    def _directions(self, u, v, intrinsics):
        height, width = self.raster_hw
        top, bottom, left, right = self.crop
        fx, fy, cx, cy = intrinsics
        u_full = (left + u * (width - left - right)) / width
        v_full = (top + v * (height - top - bottom)) / height
        return np.column_stack(((u_full - cx) / fx, (v_full - cy) / fy, np.ones_like(u_full)))

    def frustum(self, intrinsics):
        corners = self._directions(np.array([0, 1, 1, 0]), np.array([0, 0, 1, 1]), intrinsics)
        corners *= min(1.4, self.far)
        sides = np.stack((np.zeros_like(corners), corners), axis=1)
        bounds = np.stack((corners, np.roll(corners, -1, axis=0)), axis=1)
        return np.concatenate((sides, bounds)).astype(np.float32)

    def hits(self, normalized, intrinsics, stride=8):
        height, width = normalized.shape
        xx, yy = np.meshgrid(np.arange(stride // 2, width, stride), np.arange(stride // 2, height, stride))
        samples = normalized[yy, xx]
        depth_m = self.near + (samples + 0.5) * (self.far - self.near)
        # PHP maps invalid and far-clipped input to the same normalized maximum.
        valid = np.isfinite(depth_m) & (depth_m > 0) & (samples < 0.5)
        rays = self._directions((xx[valid] + 0.5) / width, (yy[valid] + 0.5) / height, intrinsics)
        return (rays * depth_m[valid, None]).astype(np.float32)


def _legacy_camera():
    from holosoma.config_values.wbt.g1.sensor import d435i_front_depth_camera as camera

    vfov = np.deg2rad(camera.vertical_fov)
    hfov = 2 * np.arctan(np.tan(vfov / 2) * camera.width / camera.height)
    wxyz = camera.mount.orientation
    optical = Rotation.from_quat(np.roll(wxyz, -1)).as_matrix() @ np.diag([1, -1, -1])
    return {"parent_link": camera.mount.target, "offset_m": camera.mount.position, "raster_hw": (camera.height, camera.width),
            "crop_tblr": (2, 0, 4, 4), "fov_deg": [np.rad2deg(hfov), camera.vertical_fov], "near_m": 0.3, "far_m": 3.0}, optical
