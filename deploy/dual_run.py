"""Check or run a dual D435 Student on the G1 external PC."""

import argparse
import multiprocessing
import os
from pathlib import Path
import signal
import socket
import time

import numpy as np

from deploy.dual_contract import CAMERA_ORDER, CONTROL_HZ, RIG
from deploy.dual_input import DepthUnavailable, LiveHistory, PairBuffer, ros_receive_depth
from deploy.dual_models import check_bundle_output, load_bundle


def wait_for_pairs(worker, history, timeout):
    deadline = time.monotonic() + timeout
    start_sequence, first, _, _ = history.buffer.status()
    skews = []
    while time.monotonic() < deadline:
        if not worker.is_alive():
            raise RuntimeError(f"ROS depth receiver exited with status {worker.exitcode}")
        sequence, stamp, skew, _ = history.buffer.status()
        if not first and sequence:
            first = stamp
            start_sequence = sequence
        if sequence and history.liveness().state == "OK":
            try:
                history.get_latest()
            except DepthUnavailable:
                continue
            skews.append(skew)
            if stamp - first >= 1_000_000_000:
                rate = 1e9 * (sequence - start_sequence) / (stamp - first)
                if rate < 20:
                    raise RuntimeError(f"Depth check saw only {rate:.1f} usable upper/lower pairs per second")
                return rate, max(skews) / 1e6
        time.sleep(1 / CONTROL_HZ)
    raise TimeoutError("Timed out waiting for paired RealSense images and CameraInfo")


def run(args):
    bundle = load_bundle(args.models) if args.models is not None else None
    context = multiprocessing.get_context("spawn")
    buffer, stop = PairBuffer(context), context.Event()
    cameras = [RIG["cameras"][name] for name in CAMERA_ORDER]
    topics = [camera[key] for key in ("topic", "camera_info_topic") for camera in cameras]
    worker = context.Process(target=ros_receive_depth, args=(buffer, stop, *topics), name="dual-d435-ros-receiver")
    history = LiveHistory(buffer)
    worker.start()
    try:
        rate, skew = wait_for_pairs(worker, history, args.timeout)
        print(f"Validated both cameras, {rate:.1f} paired frames/s, max observed skew {skew:.1f} ms", flush=True)
        if bundle is None:
            return
        manifest, paths, backbone, actor = bundle
        actions = check_bundle_output(backbone, actor, history.get_latest())
        if not args.real:
            print(f"ONNX check completed with live depth and synthetic stand input, {actions.shape[1]} finite actions")
            return
        from deploy.dual_policy import DualD435Policy, policy_config

        control = manifest["control"]
        config = policy_config(paths, control, args.interface, wireless_buttons=args.wireless_buttons)
        policy_class = DualD435Policy
        if os.environ.get("G1_TRACE_DIR"):
            from deploy.dual_recording import RecordedDualD435Policy

            policy_class = RecordedDualD435Policy
        policy = policy_class(config, history, args.imu_frame, control["action_clip"], backbone, actor,
                              wireless_buttons=args.wireless_buttons)
        policy.run()
    finally:
        stop.set()
        worker.join(timeout=3)
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=3)
        if worker.is_alive():
            worker.kill()
            worker.join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, help="Directory holding the exported dual model bundle")
    parser.add_argument("--timeout", type=float, default=30, help="Seconds to wait for both cameras")
    parser.add_argument("--real", action="store_true", help="Connect to the G1 hardware, otherwise only check depth/ONNX")
    parser.add_argument("--interface", help="Robot-facing Ethernet interface required with --real")
    parser.add_argument("--imu-frame", choices=("torso", "pelvis"), help="Frame of the Unitree LowState IMU")
    parser.add_argument("--wireless-buttons", action="store_true",
                        help="With --real, auto-start in stand; A toggles forward/stand, Y holds, L1+R1 exits. "
                             "Analog sticks are ignored")
    args = parser.parse_args()
    if not np.isfinite(args.timeout) or args.timeout <= 1:
        parser.error("--timeout must be a finite duration over one second")
    if args.wireless_buttons and not args.real:
        parser.error("--wireless-buttons requires --real")
    if args.real:
        if not (args.models and args.interface and args.interface != "lo" and args.imu_frame):
            parser.error("--real requires --models, a robot-facing --interface, and --imu-frame")
        socket.if_nametoindex(args.interface)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        run(args)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
