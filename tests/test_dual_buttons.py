"""Wireless button behavior with a fake SDK; no hardware participants."""

from collections import deque
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from loguru import logger

from deploy.dual_buttons import A, QUIT, Y, WirelessButtons
from deploy.dual_policy import DualD435Policy


class WirelessButtonTest(unittest.TestCase):
    def setUp(self):
        # Construct only the state needed by the real command handlers, without
        # invoking the policy constructor or a Unitree SDK factory.
        self.policy = policy = object.__new__(DualD435Policy)
        policy.wireless_buttons = True
        policy.num_dofs = 29
        policy.interface = Mock()
        state = np.zeros((1, 71))
        state[0, 3] = 1.
        policy.interface.get_low_state.return_value = state
        policy._depth_sensor = Mock()
        policy._depth_sensor.liveness.return_value = SimpleNamespace(state="OK")
        policy.use_policy_action = False
        policy.get_ready_state = False
        policy._stiff_hold_active = True
        policy._damping_mode_active = False
        policy.last_policy_action = np.ones((1, 29))
        policy.velocity_command_dim = 15
        policy.velocity_command = np.zeros((1, 15))
        policy.active_velocity_command_idx = 0
        policy.speed_mode = 0
        policy.depth_frame_buffer = deque()
        policy._recording = False
        policy.logger = logger
        self.buttons = WirelessButtons(policy.interface, lambda: policy.use_policy_action,
                                       lambda: policy.active_velocity_command_idx == 1)

    def poll(self, keys=0, *, message=True, **axes):
        self.policy.interface.get_joystick_msg.return_value = (
            SimpleNamespace(keys=keys, **axes) if message else None
        )
        self.assertIsNone(self.buttons.poll_velocity())
        for command in self.buttons.poll_commands():
            self.policy._dispatch_command(command)

    def test_neutral_auto_starts_stand_and_a_toggles_once_per_press(self):
        self.poll(A)
        self.assertFalse(self.policy.use_policy_action)
        self.poll()
        self.assertTrue(self.policy.use_policy_action)
        self.assertEqual(self.policy.active_velocity_command_idx, 0)
        self.poll(A)
        self.assertEqual(self.policy.active_velocity_command_idx, 1)
        for _ in range(10):
            self.poll(A)
        self.assertEqual(self.policy.active_velocity_command_idx, 1)
        self.poll()
        self.poll(A)
        self.assertEqual(self.policy.active_velocity_command_idx, 0)
        self.assertTrue(self.policy.use_policy_action)

    def test_sticks_and_gain_buttons_never_change_motion_or_kp(self):
        self.poll()
        for keys in (0, 4096, 8192, 16384, 32768, 4, 512):
            self.poll(keys, lx=1., ly=1., rx=-1.)
        self.assertEqual(self.policy.active_velocity_command_idx, 0)
        self.assertTrue(self.policy.use_policy_action)
        self.policy.interface.send_low_command.assert_not_called()

    def test_y_wins_over_a_and_resume_always_starts_in_stand(self):
        self.poll()
        self.poll(A)
        self.poll()
        self.poll(A | Y)
        self.assertFalse(self.policy.use_policy_action)
        self.assertTrue(self.policy._stiff_hold_active)
        self.assertEqual(self.policy.active_velocity_command_idx, 0)
        self.poll(A)  # No neutral release after hold yet.
        self.assertFalse(self.policy.use_policy_action)
        self.poll()
        self.poll(A)
        self.assertTrue(self.policy.use_policy_action)
        self.assertEqual(self.policy.active_velocity_command_idx, 0)
        self.poll()
        self.poll(A)
        self.assertEqual(self.policy.active_velocity_command_idx, 1)

    def test_camera_hold_and_recovery_never_resume_forward_automatically(self):
        self.poll()
        self.poll(A)
        self.policy._handle_init_state()  # Same path used by stale depth.
        self.poll(A)  # Continuing to hold A is not a fresh start press.
        self.assertFalse(self.policy.use_policy_action)
        self.poll()
        self.policy._depth_sensor.liveness.return_value.state = "FAILED"
        self.poll(A)
        self.assertFalse(self.policy.use_policy_action)
        self.poll()
        self.policy._depth_sensor.liveness.return_value.state = "OK"
        self.poll()
        self.assertFalse(self.policy.use_policy_action)
        self.poll(A)
        self.assertTrue(self.policy.use_policy_action)
        self.assertEqual(self.policy.active_velocity_command_idx, 0)

    def test_missing_or_invalid_controller_data_requires_manual_resume(self):
        self.poll()
        self.poll(A)
        self.poll(message=False)
        self.assertFalse(self.policy.use_policy_action)
        self.poll(A)
        self.assertFalse(self.policy.use_policy_action)
        self.poll()
        self.assertFalse(self.policy.use_policy_action)
        self.poll(A)
        self.assertTrue(self.policy.use_policy_action)
        for invalid in (-1, 65536, float("nan"), "256"):
            self.poll(invalid)
            self.assertFalse(self.policy.use_policy_action)

    def test_invalid_lowstate_blocks_auto_start_and_a_can_retry(self):
        self.policy.interface.get_low_state.return_value = np.zeros((1, 71))
        self.poll()
        self.assertFalse(self.policy.use_policy_action)
        self.policy.interface.get_low_state.return_value[0, 3] = 1.
        self.poll(A)
        self.assertTrue(self.policy.use_policy_action)
        self.assertEqual(self.policy.active_velocity_command_idx, 0)

    def test_quit_has_priority_over_forward_even_before_initial_neutral(self):
        with self.assertRaises(SystemExit) as error:
            self.poll(QUIT | A | Y)
        self.assertEqual(error.exception.code, 0)
        self.assertFalse(self.policy.use_policy_action)

    def test_ctrl_c_and_quit_send_final_damping_without_policy_inference(self):
        for reason in (KeyboardInterrupt(), SystemExit(0), RuntimeError("failed")):
            self.policy.use_policy_action = True
            self.policy._damping_mode_active = False
            observed = []

            def final_command():
                observed.append((self.policy.use_policy_action, self.policy._damping_mode_active,
                                 self.policy.active_velocity_command_idx))

            with patch("holosoma_inference.policies.depth_distillation.DepthDistillationPolicy.run",
                       side_effect=reason), patch.object(self.policy, "policy_action", side_effect=final_command):
                with self.assertRaises(type(reason)):
                    self.policy.run()
            self.assertEqual(observed, [(False, True, 0)])


if __name__ == "__main__":
    unittest.main()
