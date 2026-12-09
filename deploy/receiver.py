"""The shared ROS 2 receiver for the hardware and simulator deploys."""

import ctypes
import math
import signal
import time
from dataclasses import dataclass
from multiprocessing import shared_memory


@dataclass(frozen=True)
class DepthInput:
    topic: str
    encoding: str
    width: int
    height: int
    output_hz: float
    latched_camera_info: bool = False


SHM_NAME = "depth_img_shm"
DEPTH_CLOCKS = (
    "depth_header_ns", "depth_receive_unix_ns", "depth_receive_ns", "depth_prepare_start_ns",
    "depth_shm_copy_start_ns", "depth_publish_ns", "depth_publish_period_ns",
)


class DepthStamp(ctypes.Structure):
    """The writer marks an in-flight image copy with an odd sequence value."""

    _fields_ = [("generation", ctypes.c_uint64), ("clocks", ctypes.c_int64 * len(DEPTH_CLOCKS)),
                ("intrinsics", ctypes.c_double * 4)]


# Assigned by the launcher in the policy process, and passed separately to the spawned receiver.
depth_stamp: DepthStamp | None = None


def relay_depth(config: DepthInput, ready, stop, stamp: DepthStamp | None = None) -> None:
    """Own the depth block and publish the upstream liveness heartbeat."""
    # Keep ROS and Unitree SDK initialization in different processes.
    import numpy as np
    import rclpy
    import torch
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import CameraInfo, Image

    from holosoma_inference.sensors.depth_heartbeat import (
        STATE_FAILED,
        STATE_RECONNECTING,
        DepthHeartbeatPublisher,
        default_heartbeat_endpoint,
    )

    from deploy.depth import POLICY_SHAPE, decode_image, php_tensor

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    torch.set_num_threads(1)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Node("php_depth_receiver")
    block = None
    target = None
    heartbeat = None
    pending = None
    sequence = 0
    last_frame = 0.0
    last_heartbeat = 0.0
    period = 1.0 / config.output_hz
    last_publish_ns = 0
    intrinsics = (0., 0., 0., 0.)

    def receive(image: Image) -> None:
        nonlocal pending
        pending = (image, time.monotonic_ns(), time.time_ns()) if stamp is not None else (image, 0, 0)

    def camera_info(info: CameraInfo) -> None:
        nonlocal intrinsics
        if (info.width, info.height) != (config.width, config.height):
            return
        fx, fy, cx, cy = info.p[0], info.p[5], info.p[2], info.p[6]
        if fx > 0 and fy > 0 and all(map(math.isfinite, (fx, fy, cx, cy))):
            intrinsics = (fx / info.width, fy / info.height, (cx + 0.5) / info.width, (cy + 0.5) / info.height)

    qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT, durability=DurabilityPolicy.VOLATILE)

    try:
        heartbeat = DepthHeartbeatPublisher(default_heartbeat_endpoint(SHM_NAME))
        node.create_subscription(Image, config.topic, receive, qos)
        if stamp is not None:
            durability = DurabilityPolicy.TRANSIENT_LOCAL if config.latched_camera_info else DurabilityPolicy.VOLATILE
            reliability = ReliabilityPolicy.RELIABLE if config.latched_camera_info else ReliabilityPolicy.BEST_EFFORT
            info_qos = QoSProfile(depth=1, reliability=reliability, durability=durability)
            prefix = config.topic.rpartition('/')[0]
            node.create_subscription(CameraInfo, f"{prefix}/camera_info", camera_info, info_qos)
        node.get_logger().info(f"Waiting for {config.topic} ({config.encoding}, {config.width}x{config.height})")
        while not stop.is_set():
            rclpy.spin_once(node, timeout_sec=0.02)
            now = time.monotonic()
            frame = None
            if pending is not None and now - last_frame >= period:
                image, receive_ns, receive_unix_ns = pending
                pending = None
                prepare_start_ns = time.monotonic_ns() if stamp is not None else 0
                try:
                    if (image.encoding, image.width, image.height) != (config.encoding, config.width, config.height):
                        raise ValueError(f"received {image.encoding} {image.width}x{image.height}")
                    frame = php_tensor(decode_image(image))
                except ValueError as error:
                    node.get_logger().warning(f"Discarding depth frame: {error}", throttle_duration_sec=2.0)

            if frame is not None:
                if block is None:
                    block = shared_memory.SharedMemory(name=SHM_NAME, create=True, size=frame.nbytes)
                    target = np.ndarray(POLICY_SHAPE, dtype=np.float32, buffer=block.buf)
                if stamp is not None:
                    stamp.generation = 2 * sequence + 1
                    copy_start_ns = time.monotonic_ns()
                np.copyto(target, frame)
                sequence += 1
                if stamp is not None:
                    publish_ns = time.monotonic_ns()
                    header = image.header.stamp
                    stamp.clocks[:] = (header.sec * 1_000_000_000 + header.nanosec, receive_unix_ns, receive_ns,
                                       prepare_start_ns, copy_start_ns, publish_ns,
                                       publish_ns - last_publish_ns if last_publish_ns else 0)
                    stamp.intrinsics[:] = intrinsics
                    stamp.generation = 2 * sequence
                    last_publish_ns = publish_ns
                last_frame = last_heartbeat = now
                heartbeat.publish(sequence)
                if sequence == 1:
                    node.get_logger().info(f"First frame written to {SHM_NAME} {POLICY_SHAPE}, {frame.nbytes} bytes")
                    ready.set()
            elif sequence and now - last_heartbeat >= 0.1:
                # Keep reporting the same sequence on a pause. The policy tracks its age locally.
                state = STATE_FAILED if now - last_frame >= 0.5 else STATE_RECONNECTING
                heartbeat.publish(sequence, state)
                last_heartbeat = now
    finally:
        if heartbeat is not None:
            heartbeat.close()
        if block is not None:
            target = None
            block.close()
            block.unlink()
        node.destroy_node()
        rclpy.try_shutdown()
