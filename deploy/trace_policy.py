"""Record the control timing, robot state, and depth used by the PHP policy."""

import hashlib
import os
import threading
import time
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from loguru import logger

from holosoma_inference.policies.depth_distillation import DepthDistillationPolicy

from deploy import receiver
from deploy.capture_camera import record_camera
from deploy.depth import CAMERA_SHAPE, DEPTH_CROP, FAR_M, NEAR_M
from deploy.recording import RolloutWriter
from deploy.receiver import DEPTH_CLOCKS

CONTROL_STAGES = ("read_state", "preprocessing", "inference", "postprocessing", "action_pub")


class _Observed:
    def __init__(self, target, policy):
        self._target = target
        self._policy = policy

    def __getattr__(self, name):
        return getattr(self._target, name)


class _ObservedSession(_Observed):
    def __init__(self, target, policy, name):
        super().__init__(target, policy)
        self._name = name

    def run(self, outputs, input_feed):
        recording = self._policy._trace_row is not None
        if recording and self._policy._record_policy_tensors:
            self._policy._record(**{f"{self._name}_in_{name}": value for name, value in input_feed.items()})
        start_ns = time.monotonic_ns() if recording else 0
        result = self._target.run(outputs, input_feed)
        end_ns = time.monotonic_ns() if recording or self._name == "student" else 0
        if self._name == "student":
            self._policy._student_finished(end_ns)
        if recording:
            self._policy._record(**{f"{self._name}_onnx_ms": (end_ns - start_ns) / 1e6})
            if self._name == "backbone":
                depth = next(iter(input_feed.values()))
                self._policy._trace_policy_depth(depth)
        if recording and self._policy._record_policy_tensors:
            self._policy._record(**{f"{self._name}_out_{name}": value for name, value in zip(outputs, result, strict=True)})
        return result


class _ObservedSdk(_Observed):
    def read_low_state(self):
        state = self._target.read_low_state()
        if self._policy._trace_row is not None:
            self._policy._record(sdk_state_tick=state.tick, sdk_mode_machine=state.mode_machine)
        return state

    def write_low_command(self, command):
        self._target.write_low_command(command)
        if self._policy._trace_row is not None:
            self._policy._sdk_command = command
            self._policy._record(sdk_write_ns=time.monotonic_ns())


class _ObservedDepthSensor(_Observed):
    def get_latest(self):
        if self._policy._trace_row is None:
            return self._target.get_latest()

        stamp = receiver.depth_stamp
        generation = stamp.generation if stamp is not None else 0
        start_ns = time.monotonic_ns()
        frame = self._target.get_latest()
        sampled_ns = time.monotonic_ns()
        self._policy._record(depth_read_ns=sampled_ns, depth_shm_read_ms=(sampled_ns - start_ns) / 1e6)
        if stamp is not None and generation > 0 and generation % 2 == 0:
            clocks = tuple(stamp.clocks)
            intrinsics = tuple(stamp.intrinsics)
            if stamp.generation == generation:
                self._policy._record(depth_frame_seq=generation // 2, camera_intrinsics=intrinsics,
                                     **dict(zip(DEPTH_CLOCKS, clocks, strict=True)))
        return frame

    def liveness(self):
        status = self._target.liveness()
        if self._policy._trace_row is not None and status is not None and status.checked:
            self._policy._record(
                depth_seq=status.seq if status.seq is not None else -1,
                depth_age_s=status.stale_s,
                depth_status={"OK": 1, "RECONNECTING": 2, "FAILED": 3}.get(status.state, 0),
            )
        return status


class _Odometry:
    def __init__(self, sdk, period_s):
        self.latest = dict(odom_sample_ns=0, odom_valid=False, odom_position=(0., 0., 0.),
                           odom_quaternion_wxyz=(0., 0., 0., 0.), odom_velocity=(0., 0., 0.), odom_yaw_speed=0.)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, args=(sdk, period_s), name="g1-rollout-odom", daemon=True)
        self._thread.start()

    def _poll(self, sdk, period_s):
        while not self._stop.is_set():
            odom = sdk.read_odom_state()
            position = odom.position
            quat = odom.quat
            valid = bool(np.isfinite(position).all() and np.isfinite(quat).all() and np.linalg.norm(quat) > 0.5)
            # Replace the sample atomically. The control loop never waits for the SDK odometry read.
            self.latest = dict(odom_sample_ns=time.monotonic_ns(), odom_valid=valid, odom_position=position,
                               odom_quaternion_wxyz=quat, odom_velocity=odom.velocity, odom_yaw_speed=odom.yaw_speed)
            self._stop.wait(period_s)

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class RecordedDepthPolicy(DepthDistillationPolicy):
    """Add telemetry to the control loop through Holosoma's existing hooks."""

    _writer = None
    _trace_row = None

    def _load_depth_backbone(self, model_path):
        super()._load_depth_backbone(model_path)
        self._backbone_path = model_path

    def run(self):
        self._index = 0
        self._last_tick_ns = 0
        self._last_student_ns = 0
        self._last_student_tick = -2
        self._record_policy_tensors = os.environ.get("G1_TRACE_POLICY_TENSORS") == "1"
        self._capture_error = None
        self._trace_fields = {}
        self._capture_budget_ns = int(0.95 * 1e9 / self.rl_rate)
        try:
            sdk = self.interface.unitree_interface
            self._writer = self._open_trace()
            self._odom = _Odometry(sdk, 1 / self.rl_rate)
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as error:
            if self._writer is not None:
                self._writer.close()
                self._writer = None
            logger.error(f"[Rollout] recording unavailable: {error}")
            super().run()
            return

        self._observe_sessions()
        self.interface.unitree_interface = _ObservedSdk(sdk, self)
        self._depth_sensor = self._trace_depth_sensor()
        try:
            with self._trace_camera_capture():
                super().run()
        finally:
            self._odom.close()
            self._writer.close()
            if self._capture_error is not None:
                logger.warning(f"[Rollout] Some ticks could not be captured: {self._capture_error}")

    def _trace_depth_sensor(self):
        return _ObservedDepthSensor(self._depth_sensor, self)

    def _trace_camera_capture(self):
        return record_camera(self._writer.path, os.environ.get("G1_TRACE_SOURCE", "real"))

    def _trace_imu_frame(self, source):
        return "pelvis" if source == "sim" else "torso"

    def _trace_camera_metadata(self):
        return {"camera": _camera_metadata(self.config.camera)}

    def _trace_depth_field(self):
        return ("policy_depth", "f4", self.depth_image_shape)

    def _trace_policy_depth(self, depth):
        self._record(policy_depth=depth.reshape(-1, *depth.shape[-2:])[-1])

    def _open_trace(self):
        source = os.environ.get("G1_TRACE_SOURCE", "real")
        models = {"backbone": self.depth_backbone_session, "student": self.onnx_policy_session}
        metadata = {
            "source": source,
            "imu_frame": self._trace_imu_frame(source),
            "nominal_hz": self.rl_rate,
            "started_unix_ns": time.time_ns(),
            "started_monotonic_ns": time.monotonic_ns(),
            "joint_names": list(self.robot_config.dof_names),
            "joint_to_motor": list(self.robot_config.joint2motor),
            "joint_limits": _joint_limits(),
            **self._trace_camera_metadata(),
            "records_policy_tensors": self._record_policy_tensors,
            "model_joint_names": self._model_joint_names,
            "observation_terms": {
                group: [
                    {"name": term, "width": self.obs_dims[term], "history": self.history_length_dict.get(group, 1)}
                    for term in terms
                ]
                for group, terms in self.obs_terms_sorted.items()
            },
            "models": {
                "backbone": _model_metadata(self._backbone_path),
                "student": _model_metadata(self.active_model_path),
            },
            "onnx": {
                name: {"inputs": [item.name for item in model.get_inputs()], "outputs": [item.name for item in model.get_outputs()]}
                for name, model in models.items()
            },
            "odometry_clock": "monotonic_ns at the asynchronous SDK read",
        }
        dtype, inference_fields = self._trace_schema(models)
        return RolloutWriter(
            Path(os.environ["G1_TRACE_DIR"]), metadata, dtype, inference_fields=inference_fields,
            run_id=os.environ.get("G1_TRACE_RUN_ID", ""),
        )

    def _trace_schema(self, models):
        motors = self.robot_config.num_motors
        joints = self.num_dofs
        commands = self.velocity_command.shape
        common = [
            ("tick_index", "i8"), ("tick_ns", "i8"), ("tick_period_ns", "i8"), ("student_period_ns", "i8"),
            ("depth_seq", "i8"), ("depth_age_s", "f8"), ("depth_read_ns", "i8"), ("depth_frame_seq", "i8"),
            ("camera_intrinsics", "f8", (4,)), *((name, "i8") for name in DEPTH_CLOCKS),
            *((f"{stage}_ms", "f4") for stage in CONTROL_STAGES),
            ("depth_status", "u1"), ("inference_ran", "?"), ("sdk_state_tick", "u8"),
            ("sdk_mode_machine", "u1"), ("sdk_write_ns", "i8"),
            *((f"sdk_{name}", "f8", (motors,)) for name in ("q", "dq", "tau", "kp", "kd")),
            ("mode", "U10"), ("command_index", "i8"), ("speed_mode", "i8"),
            ("velocity_command", "f4", commands), ("robot_state", "f8", (1, 13 + 2 * joints)),
            ("joint_target", "f8", (joints,)), ("odom_sample_ns", "i8"), ("odom_valid", "?"),
            ("odom_position", "f8", (3,)), ("odom_quaternion_wxyz", "f8", (4,)),
            ("odom_velocity", "f8", (3,)), ("odom_yaw_speed", "f8"),
        ]
        inference = [("backbone_onnx_ms", "f4"), ("student_onnx_ms", "f4"), ("depth_shm_read_ms", "f4"),
                     self._trace_depth_field()]
        if self._record_policy_tensors:
            inference.extend([("actor_obs", "f8", self.obs_buf_dict["actor_obs"].shape),
                              ("inference_velocity_command", "f4", commands),
                              ("scaled_action", "f8", (1, joints))])
            for name, model in models.items():
                inference.extend(_tensor_fields(f"{name}_in", model.get_inputs()))
                inference.extend(_tensor_fields(f"{name}_out", model.get_outputs()))
        return np.dtype([*common, *inference], align=True), tuple(field[0] for field in inference)

    def _observe_sessions(self):
        self.depth_backbone_session = _ObservedSession(self.depth_backbone_session, self, "backbone")
        self.onnx_policy_session = _ObservedSession(self.onnx_policy_session, self, "student")

    def _restore_policy_state(self, state):
        super()._restore_policy_state(state)
        if self._writer is not None:
            self._observe_sessions()

    def _record(self, **values):
        self._trace_fields.update(values)

    def policy_action(self):
        if self._writer is None:
            return super().policy_action()
        tick_ns = time.monotonic_ns()
        period_ns = tick_ns - self._last_tick_ns if self._last_tick_ns else 0
        self._last_tick_ns = tick_ns
        self._trace_row = self._writer.reserve()
        try:
            if self._trace_row is not None:
                self._trace_fields.clear()
                self._record(tick_index=self._index, tick_ns=tick_ns, tick_period_ns=period_ns, student_period_ns=0,
                             depth_seq=-1, depth_age_s=np.nan, depth_status=0, inference_ran=False, depth_frame_seq=0,
                             depth_read_ns=0, camera_intrinsics=(0., 0., 0., 0.), **dict.fromkeys(DEPTH_CLOCKS, 0))
            super().policy_action()
        finally:
            self._writer.discard()
            self._trace_row = None
            self._index += 1

    def rl_inference(self, robot_state_data):
        action = super().rl_inference(robot_state_data)
        if self._trace_row is None or not self._record_policy_tensors:
            return action
        actor_obs = self.obs_buf_dict["actor_obs"]
        command_width = self.velocity_command_dim
        student_obs = self._trace_fields["student_in_obs"]
        self._record(
            actor_obs=actor_obs,
            inference_velocity_command=student_obs[:, actor_obs.shape[1] : actor_obs.shape[1] + command_width],
            scaled_action=action,
        )
        return action

    def _student_finished(self, end_ns):
        period = end_ns - self._last_student_ns if self._index == self._last_student_tick + 1 else 0
        self._last_student_ns = end_ns
        self._last_student_tick = self._index
        if self._trace_row is not None:
            self._record(inference_ran=True, student_period_ns=period)

    def _on_command_sent(self, cmd_q, robot_state_data) -> None:
        if self._trace_row is None:
            return super()._on_command_sent(cmd_q, robot_state_data)
        if time.monotonic_ns() - self._trace_fields["tick_ns"] >= self._capture_budget_ns:
            self._writer.discard(deadline=True)
            return super()._on_command_sent(cmd_q, robot_state_data)
        mode = "idle"
        if self._trace_fields["inference_ran"]:
            mode = "policy"
        elif self.get_ready_state:
            mode = "init ramp"
        elif self._stiff_hold_active:
            mode = "stiff hold"
        elif self._damping_mode_active:
            mode = "damping"
        command = self._sdk_command
        stage_ms = self.latency_tracker.current_cycle
        self._record(
            mode=mode,
            command_index=self.active_velocity_command_idx,
            speed_mode=self.speed_mode,
            velocity_command=self.velocity_command,
            robot_state=robot_state_data,
            joint_target=cmd_q,
            sdk_q=command.q_target,
            sdk_dq=command.dq_target,
            sdk_tau=command.tau_ff,
            sdk_kp=command.kp,
            sdk_kd=command.kd,
            **{f"{stage}_ms": stage_ms.get(stage, np.nan) for stage in CONTROL_STAGES},
            **self._odom.latest,
        )
        # These views are stable until the next policy tick. Copy before releasing the slot to the writer.
        try:
            for field, value in self._trace_fields.items():
                self._trace_row[field] = value
        except (TypeError, ValueError, OverflowError) as error:
            if self._capture_error is None:
                self._capture_error = f"{field}: {error}"
            self._writer.discard()
        else:
            self._writer.commit()
        super()._on_command_sent(cmd_q, robot_state_data)


def _tensor_fields(prefix, nodes):
    for node in nodes:
        scalar = node.type.removeprefix("tensor(").removesuffix(")")
        dtype = np.dtype({"float": "float32", "double": "float64"}.get(scalar, scalar))
        shape = tuple(1 if axis == 0 and not isinstance(size, int) else size for axis, size in enumerate(node.shape))
        if not all(isinstance(size, int) for size in shape):
            raise ValueError(f"Unsupported dynamic dimension for recorded tensor {node.name}: {node.shape}")
        yield f"{prefix}_{node.name}", dtype, shape


def _model_metadata(filename: str) -> dict[str, str]:
    path = Path(filename)
    return {"name": path.name, "sha256": _sha256(path)}


def _joint_limits() -> dict:
    model = ElementTree.parse("/opt/g1-telemetry/g1.urdf")
    joints = {}
    for joint in model.findall("joint"):
        limit = joint.find("limit")
        if limit is not None:
            joints[joint.attrib["name"]] = [float(limit.attrib[key]) for key in ("lower", "upper", "velocity")]
    return {"source": "Pinned Holosoma G1 URDF", "joints": joints}


def _camera_metadata(camera) -> dict:
    pose = next(iter(camera.poses.values()))
    props = camera.props
    return {
        "parent_link": pose.parent_link.rsplit("/", 1)[-1],
        "offset_m": pose.camera_offset,
        "rpy_deg": pose.camera_rotation,
        "raster_hw": CAMERA_SHAPE,
        "crop_tblr": DEPTH_CROP,
        "fov_deg": [props.horizontal_fov, props.vertical_fov],
        "near_m": NEAR_M,
        "far_m": FAR_M,
    }
