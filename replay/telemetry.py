"""Control, camera, and joint measurements indexed by the rollout timeline."""

import numpy as np


CONTROL_DELAY = ("Tick → SDK", "Low-state read", "Preprocessing", "Observation & inference", "Postprocessing", "Command publish")
INFERENCE_DELAY = ("SHM read", "Depth encoder", "Student ONNX")
DEPTH_DELAY = ("Queue after ROS receipt", "Depth preprocessing", "SHM write", "SHM freshness")
FREQUENCY = ("Control loop", "Student execution", "Depth SHM")


def _elapsed_ms(end, start):
    return np.where((start > 0) & (end >= start), (end - start) / 1e6, np.nan)


def _hertz(period_ns, *, count=1):
    hz = np.full(len(period_ns), np.nan)
    np.divide(1e9 * count, period_ns, out=hz, where=period_ns > 0)
    return hz


class Measurements:
    def __init__(self, trace):
        data = trace.columns((
            "tick_index", "tick_ns", "tick_period_ns", "inference_ran", "student_period_ns", "depth_publish_period_ns",
            "sdk_write_ns", "read_state_ms", "preprocessing_ms", "inference_ms", "postprocessing_ms", "action_pub_ms",
            "depth_shm_read_ms", "backbone_onnx_ms", "student_onnx_ms", "depth_prepare_start_ns", "depth_receive_ns",
            "depth_shm_copy_start_ns", "depth_publish_ns", "depth_read_ns", "depth_frame_seq", "robot_state", "sdk_q",
        ))
        self.control_delay = dict(zip(CONTROL_DELAY, (
            _elapsed_ms(data["sdk_write_ns"], data["tick_ns"]), data["read_state_ms"], data["preprocessing_ms"],
            data["inference_ms"], data["postprocessing_ms"], data["action_pub_ms"],
        ), strict=True))
        self.inference_delay = dict(zip(INFERENCE_DELAY, (
            data["depth_shm_read_ms"], data["backbone_onnx_ms"], data["student_onnx_ms"],
        ), strict=True))
        self.depth_delay = dict(zip(DEPTH_DELAY, (
            _elapsed_ms(data["depth_prepare_start_ns"], data["depth_receive_ns"]),
            _elapsed_ms(data["depth_shm_copy_start_ns"], data["depth_prepare_start_ns"]),
            _elapsed_ms(data["depth_publish_ns"], data["depth_shm_copy_start_ns"]),
            _elapsed_ms(data["depth_read_ns"], data["depth_publish_ns"]),
        ), strict=True))

        tick_ns = data["tick_ns"]
        between_samples = np.diff(tick_ns, prepend=tick_ns[0])
        ticks_elapsed = np.diff(data["tick_index"], prepend=data["tick_index"][0])
        legacy_loop = _hertz(between_samples, count=ticks_elapsed)
        legacy_loop[ticks_elapsed <= 0] = np.nan
        loop = np.where(np.isnan(data["tick_period_ns"]), legacy_loop, _hertz(data["tick_period_ns"]))
        active = data["inference_ran"].astype(bool)
        legacy_student = np.where(active & np.roll(active, 1) & (ticks_elapsed == 1), legacy_loop, np.nan)
        student = np.where(np.isnan(data["student_period_ns"]), legacy_student, _hertz(data["student_period_ns"]))
        self.frequency = dict(zip(FREQUENCY, (loop, student, _hertz(data["depth_publish_period_ns"])), strict=True))

        # The policy can reuse a frame across several ticks. Keep one row per
        # published frame for summaries of the camera's own timings.
        published = np.flatnonzero(data["depth_frame_seq"] > 0)
        _, first = np.unique(data["depth_frame_seq"][published], return_index=True)
        self.depth_frames = published[first]

        joints = len(trace.joints)
        state = data["robot_state"].reshape(len(trace), -1)
        self.q = state[:, 7 : 7 + joints]
        self.dq = state[:, 13 + joints : 13 + 2 * joints]
        self.target = data["sdk_q"][:, trace.motor_order]


def joint_limits(trace, robot=None):
    catalog = trace.manifest.get("joint_limits")
    if catalog is not None:
        rows = [catalog["joints"].get(name, [np.nan] * 3) for name in trace.joints]
        return catalog["source"], np.asarray(rows, dtype=np.float64)
    if robot is None:
        import yourdfpy

        from replay.trace import robot_asset

        robot = yourdfpy.URDF.load(robot_asset("main_mesh_collision_halfspherehand.urdf"), load_meshes=False)
    rows = []
    for name in trace.joints:
        limit = robot.joint_map[name].limit
        rows.append([limit.lower, limit.upper, limit.velocity] if limit is not None else [np.nan] * 3)
    return "Pinned Holosoma G1 URDF", np.asarray(rows, dtype=np.float64)


def joint_limit_hits(q, dq, limits):
    lo, hi, speed = limits.T
    position = np.isfinite(q) & ((q < lo) | (q > hi))
    velocity = np.isfinite(dq) & (np.abs(dq) > speed)
    return position, velocity
