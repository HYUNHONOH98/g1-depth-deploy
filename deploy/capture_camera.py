"""Record camera images in a low-priority process alongside the control trace."""

import io
import multiprocessing
import os
import signal
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from loguru import logger

from deploy.recording import _assign_owner
from deploy.ros_images import image_array, raw_depth_image

RGB_TOPIC = "/camera/camera/color/image_raw"
ALIGNED_DEPTH_TOPIC = "/camera/camera/aligned_depth_to_color/image_raw"


def _image_key(message):
    header = message.header
    stamp = header.stamp.sec * 1_000_000_000 + header.stamp.nanosec
    return stamp, header.frame_id, message.width, message.height


@contextmanager
def record_camera(path, source):
    if os.environ.get("G1_TRACE_RGBD", "1") != "1":
        yield
        return
    context = multiprocessing.get_context("spawn")
    stop = context.Event()
    worker = context.Process(target=_record, args=(path, source, stop), name="g1-rgbd-writer", daemon=True)
    try:
        worker.start()
    except OSError as error:
        logger.warning(f"[RGB-D] Camera recording unavailable: {error}")
        yield
        return
    try:
        yield
    finally:
        stop.set()
        worker.join(timeout=3)
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=1)


def _write_frame(path, owner, arrival, depth, color, info):
    from PIL import Image as PillowImage

    pixels, scale = raw_depth_image(depth)
    jpeg = io.BytesIO()
    if color is not None and color.encoding in ("rgb8", "bgr8"):
        rgb = image_array(color, np.dtype("uint8"), 3)
        if color.encoding == "bgr8":
            rgb = rgb[:, :, ::-1]
        PillowImage.fromarray(rgb).save(jpeg, format="JPEG", quality=92)
    destination = path / f"rgbd_{arrival:019d}.npz"
    partial = destination.with_suffix(".npz.part")
    with partial.open("wb") as stream:
        np.savez_compressed(
            stream, depth=pixels, depth_scale=scale, rgb_jpeg=np.frombuffer(jpeg.getvalue(), dtype=np.uint8),
            intrinsics=np.asarray(info.k, dtype=np.float64).reshape(3, 3), distortion=np.asarray(info.d),
            distortion_model=info.distortion_model, header_ns=_image_key(depth)[0],
        )
    partial.chmod(0o640)
    _assign_owner(partial, owner)
    partial.replace(destination)
    return bool(jpeg.tell())


def _record(path: Path, source: str, stop) -> None:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import CameraInfo, Image

    os.nice(10)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    node = None
    count = colored = 0
    try:
        hz = float(os.environ.get("G1_RGBD_RECORD_HZ", "10"))
        if not np.isfinite(hz) or hz <= 0:
            raise ValueError("G1_RGBD_RECORD_HZ must be a positive finite rate")
        period_ns = int(1e9 / hz)
        policy_topic = os.environ.get("G1_DEPTH_TOPIC", "/camera/camera/depth/image_rect_raw")
        depth_topic = os.environ.get("G1_RGBD_DEPTH_TOPIC") or (policy_topic if source == "sim" else ALIGNED_DEPTH_TOPIC)
        color_topic = os.environ.get("G1_RGB_TOPIC", RGB_TOPIC)
        info_topic = f"{depth_topic.rpartition('/')[0]}/camera_info"
        owner = (path.stat().st_uid, path.stat().st_gid)

        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        node = Node("g1_rgbd_recorder")
        depth_queue, color_queue = deque(maxlen=8), deque(maxlen=8)
        info = None

        def on_info(message):
            nonlocal info
            k = message.k
            if k[0] > 0 and k[4] > 0 and np.isfinite(k).all():
                info = message

        images_qos = QoSProfile(depth=3, reliability=ReliabilityPolicy.BEST_EFFORT)
        info_qos = images_qos if source != "sim" else QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        node.create_subscription(Image, depth_topic, lambda message: depth_queue.append((time.monotonic_ns(), message)),
                                 images_qos)
        node.create_subscription(Image, color_topic, lambda message: color_queue.append((_image_key(message), message)),
                                 images_qos)
        node.create_subscription(CameraInfo, info_topic, on_info, info_qos)
        logger.info(f"[RGB-D] Recording up to {hz:g} Hz from {depth_topic} and {color_topic}")
        next_arrival = 0
        while not stop.is_set():
            rclpy.spin_once(node, timeout_sec=0.02)
            while depth_queue and depth_queue[0][0] < next_arrival:
                depth_queue.popleft()
            if not depth_queue or info is None:
                continue
            arrival, depth = depth_queue[0]
            key = _image_key(depth)
            if key[1:] != _image_key(info)[1:]:
                depth_queue.popleft()
                continue
            color = next((image for color_key, image in reversed(color_queue) if color_key == key), None)
            if color is None and time.monotonic_ns() - arrival < 80_000_000:
                continue
            depth_queue.popleft()
            next_arrival = arrival + period_ns
            try:
                colored += _write_frame(path, owner, arrival, depth, color, info)
                count += 1
            except ValueError as error:
                node.get_logger().warning(f"Discarding camera frame: {error}", throttle_duration_sec=2.0)
    except Exception as error:
        logger.warning(f"[RGB-D] Camera recorder stopped: {error}")
    finally:
        if node is not None:
            node.destroy_node()
            rclpy.try_shutdown()
        logger.info(f"[RGB-D] Saved {count} camera frames, {colored} with matching RGB")
