"""G1 control adapter for the dual D435 checkpoint."""

from dataclasses import replace

import numpy as np
from loguru import logger
from scipy.spatial.transform import Rotation

from holosoma_inference.config.config_values.inference import g1_wbt_distillation_d435i
from holosoma_inference.policies.depth_distillation import DepthDistillationPolicy

from deploy.dual_contract import CONTROL_HZ, INPUT_HW
from deploy.dual_input import DepthUnavailable


def policy_config(paths, control, interface):
    preset = g1_wbt_distillation_d435i
    old_robot = preset.robot
    training_names = control["dof_names"]
    if set(training_names) != set(old_robot.dof_names):
        raise ValueError("Training joint list does not match the G1 SDK configuration")
    order = [training_names.index(name) for name in old_robot.dof_names]
    defaults = tuple(control["default_joint_pos"][index] for index in order)
    motor_order = [order[index] for index in old_robot.motor2joint]
    robot = replace(old_robot, default_dof_angles=defaults,
                    default_motor_angles=tuple(defaults[index] for index in old_robot.motor2joint),
                    motor_kp=tuple(control["p_gains"][index] for index in motor_order),
                    motor_kd=tuple(control["d_gains"][index] for index in motor_order))
    props = replace(preset.camera.props, resized_height=INPUT_HW[0], resized_width=INPUT_HW[1])
    camera = replace(preset.camera, props=props)
    observation = replace(preset.observation, obs_dims={**preset.observation.obs_dims,
                                                        "cam_depth": INPUT_HW[0] * INPUT_HW[1]},
                          history_length_dict={**preset.observation.history_length_dict, "depth_obs": 1})
    task = replace(preset.task, interface=interface, rl_rate=CONTROL_HZ, model_path=tuple(map(str, paths)))
    return replace(preset, robot=robot, camera=camera, observation=observation, task=task, secondary=None)


def torso_gyro_to_pelvis(gyro, waist_angles, waist_rates):
    """Undo the torso-to-pelvis waist chain and subtract relative angular motion."""
    orientation = Rotation.identity()
    relative = np.zeros(3)
    for angle, rate, axis in zip(waist_angles, waist_rates, np.eye(3)[[2, 0, 1]], strict=True):
        relative += orientation.apply(axis) * rate
        orientation = orientation * Rotation.from_rotvec(axis * angle)
    return orientation.apply(gyro) - relative


class DualD435Policy(DepthDistillationPolicy):
    def __init__(self, config, history, imu_frame, action_clip, backbone, actor):
        self.dual_history = history
        self.imu_frame = imu_frame
        self.action_clip = action_clip
        self._validated_backbone = backbone
        self._validated_actor = actor
        super().__init__(config)

    def _load_depth_backbone(self, model_path):
        self.depth_backbone_session = self._validated_backbone
        self.depth_backbone_input_name = self._validated_backbone.get_inputs()[0].name
        self.depth_backbone_output_name = self._validated_backbone.get_outputs()[0].name
        self.depth_buffer_len, *hw = self._validated_backbone.get_inputs()[0].shape[1:]
        self.depth_image_shape = tuple(hw)
        self.depth_latent_dim = self._validated_backbone.get_outputs()[0].shape[-1]

    def _load_student_model(self, model_path):
        # Reuse the checked session and audited ONNX actuator metadata.
        import json

        ort = self._validated_actor
        self.onnx_policy_session = ort
        self.onnx_input_names = [item.name for item in ort.get_inputs()]
        self.onnx_output_names = [item.name for item in ort.get_outputs()]
        metadata = ort.get_modelmeta().custom_metadata_map
        self._model_joint_names = json.loads(metadata["joint_names"])
        self.onnx_kp = np.asarray(json.loads(metadata["kp"]))
        self.onnx_kd = np.asarray(json.loads(metadata["kd"]))
        self.policy_action_scale = np.asarray(json.loads(metadata["action_scale"]), dtype=np.float32)
        self.policy = lambda obs: self.onnx_policy_session.run(self.onnx_output_names, obs)

    def _init_depth_sensor(self):
        self._depth_sensor = self.dual_history
        self._depth_stale_warned = False

    def _get_anchor_quat(self, robot_state_data, base_quat):
        if self.imu_frame == "torso":
            return base_quat
        return super()._get_anchor_quat(robot_state_data, base_quat)

    def get_current_obs_buffer_dict(self, robot_state_data):
        obs = super().get_current_obs_buffer_dict(robot_state_data)
        if self.imu_frame == "torso":
            indices = [index for index, _ in self._waist_joint_info]
            joint_pos, joint_vel = 7, 7 + self.num_dofs + 6
            obs["base_ang_vel"] = torso_gyro_to_pelvis(
                obs["base_ang_vel"][0], robot_state_data[0, joint_pos + np.asarray(indices)],
                robot_state_data[0, joint_vel + np.asarray(indices)],
            )[None]
        return obs

    def set_velocity_command(self, idx, announce=True):
        selected = int(idx in (1, 6))
        super().set_velocity_command(selected, announce=announce and self.active_velocity_command_idx != selected)

    def _get_depth_latent(self):
        depth = self._depth_sensor.get_latest()
        latent, = self.depth_backbone_session.run([self.depth_backbone_output_name],
                                                  {self.depth_backbone_input_name: depth})
        return latent

    def _handle_start_policy(self):
        if self._depth_sensor.liveness().state == "FAILED":
            logger.warning("Cannot start the policy until both cameras deliver fresh depth")
            return
        super()._handle_start_policy()
        self.last_policy_action.fill(0)

    def rl_inference(self, robot_state_data):
        feed = self.prepare_obs_for_rl(robot_state_data)
        actions, = self.policy(feed)
        if not np.isfinite(feed["obs"]).all() or not np.isfinite(actions).all():
            raise DepthUnavailable("Nonfinite policy input or action")
        np.clip(actions, -self.action_clip, self.action_clip, out=actions)
        self.last_policy_action = actions.copy()
        if self._model2real_index is not None:
            actions = actions[:, self._model2real_index]
        self.scaled_policy_action = actions * self.policy_action_scale
        return self.scaled_policy_action

    def policy_action(self):
        # Track pre-enable history as well. During a dropout race the parent has
        # yet to send this tick's action, so enter its explicit hold path.
        try:
            if not self.use_policy_action and self._depth_sensor.liveness().state == "OK":
                self._depth_sensor.get_latest()
            super().policy_action()
        except DepthUnavailable as error:
            logger.error(f"{error}. Entering hold")
            self._handle_init_state()
            super().policy_action()
