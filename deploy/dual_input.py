"""RealSense rectified pixel mapping, timestamp pairing, and control history."""

from collections import deque
import time
from types import SimpleNamespace

import numpy as np
import torch

from deploy.dual_contract import (
    CONTROL_HZ, FAR_M, FRAME_OFFSETS, INPUT_HW, INPUT_SHAPE, RIG, prepare_metric_pair,
)

STALE_NS = 120_000_000
MAX_SKEW_NS = 16_000_000
CONTROL_PERIOD_NS = 1_000_000_000 // CONTROL_HZ


class RectifiedSampler:
    def __init__(self, width, height, projection):
        fx, fy, cx, cy = (float(projection[index]) for index in (0, 5, 2, 6))
        if width <= 0 or height <= 0 or fx <= 0 or fy <= 0 or not np.isfinite([fx, fy, cx, cy]).all():
            raise ValueError("Expected calibrated rectified CameraInfo")
        self.shape = (height, width)
        k = RIG["intrinsics"]
        # CameraInfo P uses integer pixel centers; the virtual grid uses i + .5.
        u = (np.arange(k["width"]) + .5 - k["cx"]) / k["fx"] * fx + cx
        v = (np.arange(k["height"]) + .5 - k["cy"]) / k["fy"] * fy + cy
        cols, rows = np.rint(u).astype(np.intp), np.rint(v).astype(np.intp)
        self.valid = ((rows >= 0) & (rows < height))[:, None] & ((cols >= 0) & (cols < width))[None, :]
        self.rows, self.cols = rows.clip(0, height-1), cols.clip(0, width-1)

    def __call__(self, depth):
        if depth.shape != self.shape:
            raise ValueError(f"Depth raster {depth.shape} differs from CameraInfo {self.shape}")
        data = depth[self.rows[:, None], self.cols[None, :]]
        return np.where(self.valid & np.isfinite(data) & (data > 0), data, FAR_M).astype(np.float32)


class PairMatcher:
    """Choose monotone pairs by Jetson ROS timestamps, without clock sync to the PC."""

    def __init__(self, max_skew_ns=MAX_SKEW_NS):
        self.max_skew_ns = max_skew_ns
        self.queues = (deque(maxlen=8), deque(maxlen=8))
        self.newest = [0, 0]
        self.last_receipt = [0, 0]

    def push(self, camera, stamp, receipt, frame):
        if stamp <= 0 or receipt <= 0:
            return None
        if self.last_receipt[camera] and receipt - self.last_receipt[camera] >= STALE_NS:
            self.queues[0].clear()
            self.queues[1].clear()
            self.newest[camera] = 0
        self.last_receipt[camera] = receipt
        if stamp <= self.newest[camera]:
            return None
        self.newest[camera] = stamp
        self.queues[camera].append((stamp, receipt, frame))
        upper, lower = self.queues
        while upper and lower:
            a, b = upper[0], lower[0]
            skew = a[0] - b[0]
            if abs(skew) <= self.max_skew_ns:
                upper.popleft()
                lower.popleft()
                if receipt - min(a[1], b[1]) < STALE_NS:
                    return min(a[1], b[1]), abs(skew), (a[0] + b[0]) // 2, np.stack((a[2], b[2]))
                continue
            (lower if skew > 0 else upper).popleft()
        return None


class PairBuffer:
    """A process-safe last pair. Only the ROS process writes it."""

    def __init__(self, context):
        self.lock = context.Lock()
        self.metadata = context.RawArray("q", 4)
        self.frames = context.RawArray("f", 2 * np.prod(INPUT_HW, dtype=int).item())
        self._last_status = (0, 0, 0, 0)

    def publish(self, receipt_ns, skew_ns, capture_ns, pair):
        with self.lock:
            np.copyto(np.frombuffer(self.frames, dtype=np.float32).reshape((2, *INPUT_HW)), pair)
            self.metadata[:] = self.metadata[0] + 1, receipt_ns, skew_ns, capture_ns

    def status(self):
        # A receiver killed while writing must not block the G1 control loop.
        if self.lock.acquire(timeout=.002):
            try:
                self._last_status = tuple(self.metadata)
            finally:
                self.lock.release()
        return self._last_status

    def read_new(self, sequence):
        if not self.lock.acquire(timeout=.002):
            return None
        try:
            latest, receipt, _, capture = self.metadata
            if latest == sequence:
                return None
            pair = np.frombuffer(self.frames, dtype=np.float32).reshape((2, *INPUT_HW)).copy()
            return latest, receipt, capture, pair
        finally:
            self.lock.release()


class DepthUnavailable(RuntimeError):
    """A paired observation is unavailable for a policy tick."""


class LiveHistory:
    """Read frames by relative camera time and check liveness on the PC monotonic clock."""

    def __init__(self, buffer):
        self.buffer = buffer
        self.samples = deque(maxlen=128)
        self.sequence = 0
        self.last_receipt = 0

    def liveness(self, now_ns=None):
        now = time.monotonic_ns() if now_ns is None else now_ns
        sequence, stamp, _, _ = self.buffer.status()
        age = (now - stamp) / 1e9 if sequence else float("inf")
        if not sequence or now - stamp >= STALE_NS:
            self.samples.clear()
            return SimpleNamespace(checked=True, state="FAILED", stale_s=age, seq=sequence)
        return SimpleNamespace(checked=True, state="OK", stale_s=max(0., age), seq=sequence)

    def get_latest(self, now_ns=None):
        now = time.monotonic_ns() if now_ns is None else now_ns
        update = self.buffer.read_new(self.sequence)
        if update is not None:
            sequence, receipt, capture, pair = update
            self.sequence = sequence
            if self.samples and (receipt - self.last_receipt >= STALE_NS or capture <= self.samples[-1][0]):
                self.samples.clear()
            self.last_receipt = receipt
            self.samples.append((capture, pair))
        if not self.samples or now - self.last_receipt >= STALE_NS:
            self.samples.clear()
            raise DepthUnavailable("Dual depth pair is absent or stale")
        ordered = []
        newest = self.samples[-1][0]
        for age in FRAME_OFFSETS:
            target = newest - age * CONTROL_PERIOD_NS
            ordered.append(next((pair for timestamp, pair in reversed(self.samples) if timestamp <= target),
                                self.samples[0][1]))
        return np.concatenate(ordered).reshape(1, *INPUT_SHAPE)


def ros_receive_depth(buffer, stop, upper_topic, lower_topic, upper_info, lower_info):
    """Run ROS independently of the Unitree policy's CycloneDDS participants."""
    import signal
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import CameraInfo, Image
    from deploy.depth import decode_image

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    torch.set_num_threads(1)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Node("g1_dual_depth_receiver")
    matcher = PairMatcher()
    samplers = [None, None]
    camera_keys = [None, None]

    def info(camera, msg):
        key = (msg.width, msg.height, tuple(msg.p), msg.header.frame_id)
        if key == camera_keys[camera]:
            return
        try:
            samplers[camera] = RectifiedSampler(msg.width, msg.height, msg.p)
        except ValueError:
            return
        camera_keys[camera] = key
        node.get_logger().info(f"{msg.header.frame_id}: {msg.width}x{msg.height}, "
                               f"virtual FOV coverage {samplers[camera].valid.mean():.1%}")
        matcher.queues[0].clear()
        matcher.queues[1].clear()

    def image(camera, msg):
        if samplers[camera] is None or msg.header.frame_id != camera_keys[camera][-1]:
            return
        receipt = time.monotonic_ns()
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        try:
            sample = samplers[camera](decode_image(msg))
        except ValueError as error:
            node.get_logger().warning(str(error), throttle_duration_sec=2.0)
            return
        result = matcher.push(camera, stamp, receipt, sample)
        if result is not None:
            receipt, skew, capture, raw = result
            pair = prepare_metric_pair(torch.from_numpy(raw)[None])[0].numpy()
            buffer.publish(receipt, skew, capture, pair)

    qos = QoSProfile(depth=6, reliability=ReliabilityPolicy.BEST_EFFORT)
    try:
        for camera, (depth_topic, info_topic) in enumerate(zip((upper_topic, lower_topic), (upper_info, lower_info))):
            node.create_subscription(Image, depth_topic, lambda msg, camera=camera: image(camera, msg), qos)
            node.create_subscription(CameraInfo, info_topic, lambda msg, camera=camera: info(camera, msg), qos)
        while not stop.is_set():
            rclpy.spin_once(node, timeout_sec=.02)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
