import json
import re
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

CAMERA_FILENAME = re.compile(r"rgbd_(?P<timestamp>[0-9]{19})(?:_(?P<camera>[a-z0-9-]+))?\.npz")

class Trace:
    """Index timestamps once and load one chunk of tensors at a time."""

    def __init__(self, path: Path):
        self.path = path
        self.manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest["format_version"] != 1:
            raise ValueError("Unsupported rollout format")
        self.chunks = sorted(path.glob("chunk_*.npz"))
        self.camera_frames = sorted(file for file in path.glob("rgbd_*.npz") if CAMERA_FILENAME.fullmatch(file.name))
        if not self.chunks:
            raise ValueError(f"No recorded ticks in {path}")

        timestamps = []
        for chunk in self.chunks:
            with np.load(chunk, allow_pickle=False) as data:
                timestamps.append(data["tick_ns"])
        self.ends = np.cumsum([len(ticks) for ticks in timestamps])
        self.tick_ns = np.concatenate(timestamps)
        self.seconds = (self.tick_ns - self.tick_ns[0]) / 1e9
        self._cached_chunk = -1
        self._rows = {}
        self.joints = self.manifest["joint_names"]
        self.motor_order = np.array(self.manifest["joint_to_motor"])
        self.torso = self.manifest["imu_frame"] == "torso"
        self.waist = [self.joints.index(f"waist_{axis}_joint") for axis in ("yaw", "roll", "pitch")]
        self.outputs = self.manifest["onnx"]["student"]["outputs"]
        self.depth_input = self.manifest["onnx"]["backbone"]["inputs"][0]

    def __len__(self):
        return len(self.seconds)

    def at_time(self, seconds: float) -> int:
        return max(0, int(np.searchsorted(self.seconds, seconds, side="right")) - 1)

    def at_tick(self, nanoseconds: int) -> int:
        return max(0, int(np.searchsorted(self.tick_ns, nanoseconds, side="right")) - 1)

    def frame(self, index: int) -> dict:
        chunk = int(np.searchsorted(self.ends, index, side="right"))
        if chunk != self._cached_chunk:
            with np.load(self.chunks[chunk], allow_pickle=False) as data:
                self._rows = dict(data.items())
            self._cached_chunk = chunk
        offset = index - (self.ends[chunk - 1] if chunk else 0)
        return {name: array[offset] for name, array in self._rows.items()}

    def pose(self, frame):
        state = frame["robot_state"].reshape(-1)
        q = state[7 : 7 + len(self.joints)]
        quat = state[3:7]
        if np.isfinite(quat).all() and np.linalg.norm(quat) > 0.5:
            orientation = Rotation.from_quat(np.roll(quat, -1))
            if self.torso:
                pelvis_to_torso = Rotation.from_euler("ZXY", q[self.waist])
                orientation = orientation * pelvis_to_torso.inv()
            quat = np.roll(orientation.as_quat(), 1)
        else:
            quat = np.array([1.0, 0.0, 0.0, 0.0])

        position = frame["odom_position"].copy() if frame["odom_valid"] else np.array([0.0, 0.0, 0.8])
        return position, quat, q

    def inference_vectors(self, frame):
        if not frame["inference_ran"] or "student_in_obs" not in frame:
            return np.empty(0), np.empty(0)
        return frame["student_in_obs"].ravel(), frame[f"student_out_{self.outputs[0]}"].ravel()

    def depth_tensor(self, frame, channel: int = -1) -> np.ndarray | None:
        if not frame["inference_ran"]:
            return None
        if self.manifest.get("policy_depth_layout") == "sparse_current_native_pair":
            pair = frame.get("policy_depth")
            if pair is None or not -len(pair) <= channel < len(pair):
                return None
            image = pair[channel]
            return image if np.isfinite(image).any() else None
        tensor = frame.get(f"backbone_in_{self.depth_input}")
        if channel == -1:
            tensor = frame.get("policy_depth", tensor)
        if tensor is None:
            return None
        images = tensor.reshape(-1, *tensor.shape[-2:])
        return images[channel] if -len(images) <= channel < len(images) else None

    def depth_preview(self, frame, channel: int = -1) -> np.ndarray:
        image = self.depth_tensor(frame, channel)
        if image is None:
            return np.zeros((58, 87), dtype=np.uint8)
        return np.nan_to_num(np.clip((image + 0.5) * 255, 0, 255)).astype(np.uint8)

    def joint_targets(self, frame):
        return frame["sdk_q"][self.motor_order]

    def columns(self, names):
        columns = {name: [] for name in names}
        for filename in self.chunks:
            with np.load(filename, allow_pickle=False) as chunk:
                rows = len(chunk["tick_ns"])
                for name in names:
                    values = chunk[name] if name in chunk else np.full(rows, np.nan)
                    columns[name].append(values)
        return {name: np.concatenate(parts) for name, parts in columns.items()}


def robot_asset(filename: str) -> Path:
    package = Path(next(iter(find_spec("holosoma").submodule_search_locations)))
    return package / "data" / "robots" / "g1" / filename
