"""Launch the same receiver and upstream policy for either source of robot I/O."""

import multiprocessing
import os
import signal
import socket
import sys
import time
from pathlib import Path

from deploy import receiver
from deploy.receiver import DepthInput, DepthStamp, relay_depth


def deploy() -> None:
    interface = os.environ.get("G1_DDS_INTERFACE", "lo")
    socket.if_nametoindex(interface)
    directory = Path(os.environ.get("G1_MODELS_DIR", "/opt/models"))
    models = [str(directory / name) for name in ("depth_backbone.onnx", "student.onnx")]
    for filename in models:
        if not Path(filename).is_file():
            raise FileNotFoundError(filename)

    camera = DepthInput(
        topic=os.environ.get("G1_DEPTH_TOPIC", "/camera/camera/depth/image_rect_raw"),
        encoding=os.environ.get("G1_DEPTH_ENCODING", "16UC1"),
        width=int(os.environ.get("G1_DEPTH_WIDTH", 424)),
        height=int(os.environ.get("G1_DEPTH_HEIGHT", 240)),
        output_hz=float(os.environ.get("G1_DEPTH_SHM_HZ", 10)),
        latched_camera_info=os.environ.get("G1_TRACE_SOURCE") == "sim",
    )

    context = multiprocessing.get_context("spawn")
    ready, stop = context.Event(), context.Event()
    recording = bool(os.environ.get("G1_TRACE_DIR"))
    receiver.depth_stamp = context.RawValue(DepthStamp) if recording else None
    worker = context.Process(target=relay_depth, args=(camera, ready, stop, receiver.depth_stamp),
                             name="php-depth-receiver")
    worker.start()
    try:
        timeout = float(os.environ.get("G1_DEPTH_START_TIMEOUT", 30))
        deadline = time.monotonic() + timeout
        while not ready.wait(timeout=0.1):
            if not worker.is_alive():
                raise RuntimeError(f"Depth receiver exited with code {worker.exitcode}")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"No usable image from {camera.topic} after {timeout:g} seconds")

        from holosoma_inference.run_policy import main

        sys.argv[1:] = [
            "inference:g1-wbt-distillation-d435i",
            "--task.interface", interface,
            "--task.model-path", repr(models),
        ]
        if os.environ.get("G1_SIM_START_ID"):
            policy_type = "depth_distillation_trace_training_start" if recording else "depth_distillation_training_start"
            sys.argv[1:] += ["--task.policy-type", policy_type]
        elif recording:
            sys.argv[1:] += ["--task.policy-type", "depth_distillation_trace"]
        main()
    finally:
        stop.set()
        worker.join(timeout=3)
        if worker.is_alive():
            worker.terminate()
            worker.join()


if __name__ == "__main__":
    # Docker's stop signal should unwind the same cleanup path as Ctrl-C.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        deploy()
    except KeyboardInterrupt:
        pass
