"""Back-project recorded depth pixels and color them from the same camera frame."""

import io
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from replay.trace import CAMERA_FILENAME

MAX_CAMERA_DEPTH_M = 8.0
MAX_POINTS = 120_000


@dataclass
class CloudFrame:
    pose_index: int
    points: np.ndarray
    colors: np.ndarray
    image: np.ndarray | None
    source: str


def camera_streams(trace):
    cameras = trace.manifest.get("cameras")
    if not cameras:
        return [DepthCloud(trace)]
    return [DepthCloud(trace, name=name, metadata=metadata) for name, metadata in cameras.items()]


class DepthCloud:
    def __init__(self, trace, *, name=None, metadata=None):
        self.trace = trace
        self.name = name
        if metadata is None:
            metadata = trace.manifest.get("camera")
        if metadata is None:
            metadata, self.orientation = _legacy_camera()
        elif "optical_to_torso_wxyz" in metadata:
            self.orientation = Rotation.from_quat(np.roll(metadata["optical_to_torso_wxyz"], -1)).as_matrix()
        else:
            optical_in_torso = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
            self.orientation = Rotation.from_euler("xyz", metadata["rpy_deg"], degrees=True).as_matrix() @ optical_in_torso
        self.parent_link = metadata["parent_link"]
        self.offset = np.asarray(metadata["offset_m"])
        self.raster_hw = metadata["raster_hw"]
        self.crop = metadata["crop_tblr"]
        self.near = metadata["near_m"]
        self.far = metadata["far_m"]
        self.policy_channel = metadata.get("policy_channel", -1)
        self.fallback = metadata.get("normalized_intrinsics")
        if self.fallback is None:
            focal = 0.5 / np.tan(np.deg2rad(metadata["fov_deg"]) / 2)
            self.fallback = [*focal, 0.5, 0.5]
        self.fallback = np.asarray(self.fallback)
        self.frames, stamps = [], []
        for path in trace.camera_frames:
            match = CAMERA_FILENAME.fullmatch(path.name)
            if match is not None and match["camera"] == name:
                self.frames.append(path)
                stamps.append(int(match["timestamp"]))
        self.timestamps = np.array(stamps, dtype=np.int64)
        self.freshness_ns = max(350_000_000, int(2 * np.median(np.diff(self.timestamps)))) if len(self.timestamps) > 1 else 350_000_000
        self._last = -1
        self._captured = None

    def sample(self, index, frame):
        tick_ns = frame["tick_ns"]
        camera_index = np.searchsorted(self.timestamps, tick_ns, side="right") - 1
        if camera_index >= 0 and tick_ns - self.timestamps[camera_index] <= self.freshness_ns:
            if camera_index != self._last:
                pose_index = self.trace.at_tick(self.timestamps[camera_index])
                self._captured = self._load(self.frames[camera_index], pose_index)
                self._last = camera_index
            return self._captured
        return self.sample_policy(index, frame)

    def sample_policy(self, index, frame, *, preview=False):
        depth = self.trace.depth_tensor(frame, self.policy_channel)
        if depth is None and self.trace.manifest.get("policy_depth_layout") == "sparse_current_native_pair":
            # Hold the most recent recorded pair for display at intervening ticks.
            tick = frame["tick_ns"]
            while index > 0 and tick - frame["tick_ns"] < 150_000_000:
                index -= 1
                frame = self.trace.frame(index)
                if not frame["inference_ran"]:
                    break
                depth = self.trace.depth_tensor(frame, self.policy_channel)
                if depth is not None and tick - frame["tick_ns"] <= 150_000_000:
                    break
                depth = None
        if depth is None:
            return None
        intrinsics = np.asarray(frame.get("camera_intrinsics", self.fallback)) if self.name is None else self.fallback
        if not (np.isfinite(intrinsics).all() and np.all(intrinsics[:2] > 0)):
            intrinsics = self.fallback
        points = self._policy_points(depth, intrinsics)
        image = self.trace.depth_preview(frame, self.policy_channel) if preview else None
        return CloudFrame(index, points, _depth_colors(points, self.far), image, "Policy depth")

    def _load(self, path, pose_index):
        from PIL import Image

        with np.load(path, allow_pickle=False) as data:
            depth = data["depth"].astype(np.float32) * data["depth_scale"]
            pixels = data["rgb_jpeg"]
            rgb = None
            if pixels.size:
                with Image.open(io.BytesIO(pixels.tobytes())) as image:
                    rgb = np.asarray(image.convert("RGB"))
            points, colors = _camera_points(depth, rgb, data["intrinsics"], data["distortion"], str(data["distortion_model"]))
        return CloudFrame(pose_index, points, colors, rgb, "Camera RGB-D" if rgb is not None else "Camera depth")

    def mount_pose(self, torso_pos, torso_rotation):
        return torso_pos + torso_rotation @ self.offset, torso_rotation @ self.orientation

    def _policy_points(self, normalized, intrinsics):
        height, width = normalized.shape
        samples_y, samples_x = np.nonzero(np.isfinite(normalized) & (normalized < 0.5))
        depth = self.near + (normalized[samples_y, samples_x] + 0.5) * (self.far - self.near)
        valid = depth > 0
        samples_x, samples_y, depth = samples_x[valid], samples_y[valid], depth[valid]
        raster_height, raster_width = self.raster_hw
        top, bottom, left, right = self.crop
        fx, fy, cx, cy = intrinsics
        u = (left + (samples_x + 0.5) * (raster_width - left - right) / width) / raster_width
        v = (top + (samples_y + 0.5) * (raster_height - top - bottom) / height) / raster_height
        return np.column_stack(((u - cx) * depth / fx, (v - cy) * depth / fy, depth)).astype(np.float32)


def _camera_points(depth, rgb, intrinsics, distortion, distortion_model):
    stride = max(1, int(np.ceil(np.sqrt(depth.size / MAX_POINTS))))
    sampled = depth[::stride, ::stride]
    row, col = np.nonzero(np.isfinite(sampled) & (sampled > 0) & (sampled <= MAX_CAMERA_DEPTH_M))
    row, col = row * stride, col * stride
    z = depth[row, col]
    if len(z) and np.any(distortion):
        import cv2

        pixels = np.column_stack((col, row)).astype(np.float64).reshape(-1, 1, 2)
        undistort = cv2.fisheye.undistortPoints if distortion_model == "equidistant" else cv2.undistortPoints
        xy = undistort(pixels, intrinsics, distortion).reshape(-1, 2)
    else:
        xy = np.column_stack(((col - intrinsics[0, 2]) / intrinsics[0, 0],
                              (row - intrinsics[1, 2]) / intrinsics[1, 1]))
    points = np.column_stack((xy * z[:, None], z)).astype(np.float32)
    colors = rgb[row, col] if rgb is not None else _depth_colors(points, MAX_CAMERA_DEPTH_M)
    return points, colors


def _depth_colors(points, far):
    intensity = (1.0 - np.clip(points[:, 2] / far, 0., 1.))[:, None]
    return (np.array([49, 94, 138]) + intensity * np.array([71, 136, 112])).astype(np.uint8)


def _legacy_camera():
    from holosoma.config_values.wbt.g1.sensor import d435i_front_depth_camera as camera

    vfov = np.deg2rad(camera.vertical_fov)
    hfov = 2 * np.arctan(np.tan(vfov / 2) * camera.width / camera.height)
    wxyz = camera.mount.orientation
    optical = Rotation.from_quat(np.roll(wxyz, -1)).as_matrix() @ np.diag([1, -1, -1])
    return {"parent_link": camera.mount.target, "offset_m": camera.mount.position, "raster_hw": (camera.height, camera.width),
            "crop_tblr": (2, 0, 4, 4), "fov_deg": [np.rad2deg(hfov), camera.vertical_fov], "near_m": 0.3, "far_m": 3.0}, optical
