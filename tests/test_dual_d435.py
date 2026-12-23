"""Dual-camera regression tests, including a ROS publisher with no robot."""

import json
import multiprocessing
import os
from pathlib import Path
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from deploy.dual_contract import FRAME_OFFSETS, INPUT_SHAPE, RIG, RIG_SHA256, prepare_metric_pair
from deploy.dual_input import (
    CONTROL_PERIOD_NS, DepthUnavailable, LiveHistory, PairBuffer, PairMatcher, RectifiedSampler,
    ros_receive_depth,
)
from deploy.dual_models import check_bundle_output, load_bundle
from deploy.dual_policy import DualD435Policy, policy_config, torso_gyro_to_pelvis
from deploy.dual_recording import RecordedDualD435Policy, native_pair
from deploy.export_dual import PairBackbone, export, modules_from_state


class DualD435Test(unittest.TestCase):
    def test_cad_poses_and_upright_axes(self):
        for name, pitch in (("upper", 38.), ("lower", -30.)):
            camera = RIG["cameras"][name]
            rotation = Rotation.from_quat(camera["optical_to_torso_wxyz"], scalar_first=True)
            right, down, forward = rotation.apply(np.eye(3))
            if name == "upper":
                right, down = down, -right
            self.assertAlmostEqual(np.degrees(np.arctan2(forward[2], forward[0])), pitch)
            np.testing.assert_allclose(right, [0., -1., 0.], atol=1e-7)
            self.assertLess(down[2], 0.)
        raw = torch.zeros((1, 2, 60, 80))
        raw[:, 0, :, 40:] = 2.5
        raw[:, 1, :30] = 2.5
        pair = prepare_metric_pair(raw)
        for image in pair[0]:
            self.assertGreater(image[22, 40].item(), image[-22, 40].item())
        self.assertTrue((pair[0, 0, :, :14] == .5).all())
        self.assertTrue((pair[0, 1, :14, :] == .5).all())

    def test_recorded_views_keep_independent_optical_rasters(self):
        from deploy.dual_contract import upright_depth_pair

        native = torch.linspace(-.5, .5, 2 * 58 * 87).reshape(1, 2, 58, 87)
        newest = upright_depth_pair(native)
        history = torch.cat((newest, torch.zeros((1, 8, 87, 87))), dim=1).numpy()
        np.testing.assert_array_equal(native_pair(history), native[0].numpy().astype(np.float16))

    def test_pinhole_and_pairing(self):
        k = RIG["intrinsics"]
        p = [k["fx"], 0, k["cx"] - .5, 0, 0, k["fy"], k["cy"] - .5, 0, 0, 0, 1, 0]
        clean = np.arange(60 * 80, dtype=np.float32).reshape(60, 80) + 1
        sample = clean.copy()
        sample[0, 0] = 0
        sample[4, 4] = np.nan
        actual = RectifiedSampler(80, 60, p)(sample)
        clean[0, 0] = clean[4, 4] = 2.5
        np.testing.assert_array_equal(clean, actual)
        matcher = PairMatcher()
        pixel = np.ones((1, 1))
        self.assertIsNone(matcher.push(0, 100_000_000, 1, pixel))
        self.assertIsNone(matcher.push(1, 120_000_000, 2, pixel))
        stamp, skew, capture, pair = matcher.push(0, 121_000_000, 3, pixel * 2)
        self.assertEqual((stamp, skew, capture), (2, 1_000_000, 120_500_000))
        self.assertEqual(pair[:, 0, 0].tolist(), [2, 1])

    def test_50hz_history_and_stale_reset(self):
        buffer = PairBuffer(multiprocessing.get_context("spawn"))
        history = LiveHistory(buffer)
        for tick in range(50):
            now = (tick + 100) * CONTROL_PERIOD_NS
            buffer.publish(now, 0, now + 50_000_000, np.full((2, 87, 87), tick, dtype=np.float32))
            observed = history.get_latest(now).reshape(len(FRAME_OFFSETS), 2, 87, 87)
            self.assertEqual(observed[:, 0, 0, 0].tolist(), [max(0, tick - i) for i in FRAME_OFFSETS])
        now += 200_000_000
        self.assertEqual(history.liveness(now).state, "FAILED")
        with self.assertRaises(DepthUnavailable):
            history.get_latest(now)
        buffer.publish(now, 0, now + 50_000_000, np.full((2, 87, 87), .25, dtype=np.float32))
        np.testing.assert_array_equal(history.get_latest(now), np.full((1, *INPUT_SHAPE), .25, dtype=np.float32))

    def test_torso_angular_velocity_to_pelvis(self):
        np.testing.assert_allclose(torso_gyro_to_pelvis([0., 0., 2.], [0, 0, 0], [2, 0, 0]), np.zeros(3))
        np.testing.assert_allclose(torso_gyro_to_pelvis([1., 0., 0.], [np.pi/2, 0, 0], [0, 0, 0]), [0, 1, 0],
                                   atol=1e-7)

    def test_checkpoint_identity_and_onnx(self):
        from holosoma_inference.config.config_values.inference import g1_wbt_distillation_d435i

        path = os.environ.get("QA_HISTORICAL_CHECKPOINT")
        if path:
            historical = torch.load(path, map_location="cpu", weights_only=True)
            modules_from_state(historical["model_state_dict"])
        preset = g1_wbt_distillation_d435i.robot
        control = dict(dof_names=list(preset.dof_names), default_joint_pos=list(preset.default_dof_angles),
                       p_gains=[5.] * 29, d_gains=[1.] * 29, effort_limits=[1.] * 29,
                       action_scale=[1.] * 29, control_dt=.02, action_clip=100.)
        # Synthetic weights exercise the manifest/export path without promoting an older checkpoint.
        weights = {f"depth_backbone.{k}": v for k, v in PairBackbone().state_dict().items()}
        for index, (a, b) in enumerate(zip([268, 2048, 1024, 512, 256, 128], [2048, 1024, 512, 256, 128, 29])):
            weights[f"student.{2 * index}.weight"] = torch.zeros(b, a)
            weights[f"student.{2 * index}.bias"] = torch.arange(b, dtype=torch.float32) / 2048
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old = root / "wrong_rig.pt"
            torch.save({}, old)
            with self.assertRaisesRegex(ValueError, "rig"):
                export(old, root / "invalid")
            checkpoint = root / "model.pt"
            torch.save(dict(model_state_dict=weights, iter=2, dual_d435_rig_sha256=RIG_SHA256,
                            dual_d435_robot_control=control), checkpoint)
            folder = root / "exported"
            export(checkpoint, folder)
            meta, paths, backbone, actor = load_bundle(folder)
            actions = check_bundle_output(backbone, actor, np.zeros((1, *INPUT_SHAPE), dtype=np.float32))
            self.assertEqual(actions.shape, (1, 29))
            cfg = policy_config(paths, meta["control"], "lo")
            self.assertEqual(cfg.camera.props.resized_height, 87)
            self.assertEqual(cfg.task.rl_rate, 50)
            self.assertEqual(cfg.robot.motor_kp, (5.,) * 29)

            sdk = Mock(kp_level=1.0, no_action=0)
            state = np.zeros((1, 7 + 29 + 6 + 29), dtype=np.float32)
            state[0, 3] = 1.
            state[0, 7:36] = cfg.robot.default_dof_angles
            sdk.get_low_state.return_value = state
            live_buffer = PairBuffer(multiprocessing.get_context("spawn"))
            now = time.monotonic_ns()
            live_buffer.publish(now, 0, now, np.zeros((2, 87, 87), np.float32))
            with patch("holosoma_inference.policies.base.create_interface", return_value=sdk), \
                    patch("holosoma_inference.policies.base.create_input"):
                policy = DualD435Policy(cfg, LiveHistory(live_buffer), "torso", 100., backbone, actor)
                now = time.monotonic_ns()
                live_buffer.publish(now, 0, now, np.zeros((2, 87, 87), np.float32))
                policy._handle_start_policy()
                policy.set_velocity_command(6)
                policy_inputs = policy.prepare_obs_for_rl(state)["obs"]
                self.assertEqual(policy_inputs.shape, (1, 268))
                self.assertEqual(policy_inputs[0, 94], 1.)
                self.assertEqual(policy_inputs[0, 92], -1.)
                policy.policy_action()
                self.assertTrue(policy.use_policy_action)
                sdk.send_low_command.assert_called_once()
                expired = time.monotonic_ns() - 150_000_000
                live_buffer.publish(expired, 0, expired, np.zeros((2, 87, 87), np.float32))
                policy.policy_action()
                self.assertFalse(policy.use_policy_action)
                self.assertEqual(sdk.send_low_command.call_count, 2)
                self.assertIsNotNone(sdk.send_low_command.call_args.kwargs["kp_override"])

            # Drive the real recorded policy loop only through fake wireless
            # packets and a fake SDK. Verify ONNX commands and final flush.
            from deploy.dual_buttons import A, QUIT, Y

            button_cfg = policy_config(paths, meta["control"], "lo", wireless_buttons=True)
            self.assertEqual((button_cfg.task.velocity_input, button_cfg.task.state_input), ("interface", "interface"))
            sdk = Mock(kp_level=1.0, no_action=0)
            sdk.get_low_state.return_value = state
            sdk.unitree_interface.read_odom_state.return_value = SimpleNamespace(
                position=(0., 0., 0.), quat=(1., 0., 0., 0.), velocity=(0., 0., 0.), yaw_speed=0.,
            )
            packets = iter((A, 0, A, A, 0, A, 0, Y, 0, A, 0, QUIT | A))

            def packet():
                now = time.monotonic_ns()
                live_buffer.publish(now, 0, now, np.zeros((2, 87, 87), np.float32))
                return SimpleNamespace(keys=next(packets), ly=1., lx=1., rx=1.)

            sdk.get_joystick_msg.side_effect = packet
            trace_root = root / "recorded"
            trace_root.mkdir()
            with patch("holosoma_inference.policies.base.create_interface", return_value=sdk), \
                    patch.dict(os.environ, G1_TRACE_DIR=str(trace_root), G1_TRACE_RUN_ID="buttons", G1_TRACE_SOURCE="sim"), \
                    patch("holosoma_inference.inputs.impl.keyboard.get_keyboard_listener") as keyboard:
                policy = RecordedDualD435Policy(button_cfg, LiveHistory(live_buffer), "torso", 100., backbone, actor,
                                                wireless_buttons=True)
                policy.rate.sleep = lambda: None

                def send(q, dq, tau, *args, kp_override=None, kd_override=None):
                    policy.interface.unitree_interface.write_low_command(SimpleNamespace(
                        q_target=q.copy(), dq_target=dq.copy(), tau_ff=tau.copy(),
                        kp=kp_override if kp_override is not None else np.asarray(button_cfg.robot.motor_kp),
                        kd=kd_override if kd_override is not None else np.asarray(button_cfg.robot.motor_kd),
                    ))

                sdk.send_low_command.side_effect = send
                with self.assertRaises(SystemExit):
                    policy.run()
                keyboard.assert_not_called()

            recorded = trace_root / "buttons"
            report = json.loads((recorded / "manifest.json").read_text())
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["control_input"], "wireless_buttons")
            self.assertEqual(report["written_ticks"], 12)
            with np.load(recorded / "chunk_000000.npz", allow_pickle=False) as ticks:
                self.assertEqual(ticks["command_index"].tolist(), [0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0])
                self.assertEqual(ticks["mode"][[0, 1, 7, 9, -1]].tolist(),
                                 ["stiff hold", "policy", "stiff hold", "policy", "damping"])
                np.testing.assert_array_equal(ticks["sdk_kp"][-1], np.zeros(29))
                self.assertTrue((ticks["sdk_kd"][-1] > 0).all())
                self.assertFalse(ticks["inference_ran"][-1])
            manifest = folder / "dual_manifest.json"
            meta["rig_sha256"] = "another rig"
            manifest.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "rig"):
                load_bundle(folder)

    def test_ros_stereo_streams_and_camera_loss(self):
        import rclpy
        from rclpy.node import Node
        from sensor_msgs.msg import CameraInfo, Image

        context = multiprocessing.get_context("spawn")
        buffer, stop = PairBuffer(context), context.Event()
        cameras = [RIG["cameras"][name] for name in ("upper", "lower")]
        topics = [c[key] for key in ("topic", "camera_info_topic") for c in cameras]
        child = context.Process(target=ros_receive_depth, args=(buffer, stop, *topics))
        child.start()
        rclpy.init()
        node = Node("dual_d435_test_source")
        image_pubs = [node.create_publisher(Image, topic, 6) for topic in topics[:2]]
        info_pubs = [node.create_publisher(CameraInfo, topic, 6) for topic in topics[2:]]
        k = RIG["intrinsics"]
        publish_lower = threading.Event()
        publish_lower.set()

        def publish():
            stamp = node.get_clock().now().to_msg()
            for index, name in enumerate(("upper", "lower")):
                if index == 1 and not publish_lower.is_set():
                    continue
                info = CameraInfo(width=80, height=60)
                info.header.stamp, info.header.frame_id = stamp, name + "_depth_optical_frame"
                info.p = [k["fx"], 0., k["cx"] - .5, 0., 0., k["fy"], k["cy"] - .5, 0., 0., 0., 1., 0.]
                image = Image(width=80, height=60, encoding="16UC1", step=160)
                image.header = info.header
                image.data = np.full((60, 80), 1000 + index * 500, dtype="<u2").tobytes()
                info_pubs[index].publish(info)
                image_pubs[index].publish(image)
        node.create_timer(1 / 60, publish)

        def spin():
            while not stop.is_set():
                rclpy.spin_once(node, timeout_sec=.02)

        worker = threading.Thread(target=spin)
        worker.start()
        try:
            from deploy.dual_run import wait_for_pairs

            history = LiveHistory(buffer)
            rate, max_skew = wait_for_pairs(child, history, 20)
            self.assertGreater(rate, 40)
            self.assertEqual(max_skew, 0)
            depth = history.get_latest()
            np.testing.assert_allclose(depth[0, ::2, 43, 43], (1. - .1) / 2.4 - .5, atol=1e-6)
            np.testing.assert_allclose(depth[0, 1::2, 43, 43], (1.5 - .1) / 2.4 - .5, atol=1e-6)
            publish_lower.clear()
            deadline = time.monotonic() + 1
            while history.liveness().state != "FAILED" and time.monotonic() < deadline:
                time.sleep(.02)
            self.assertEqual(history.liveness().state, "FAILED")
            with self.assertRaises(DepthUnavailable):
                history.get_latest()
            publish_lower.set()
            wait_for_pairs(child, history, 5)
            self.assertEqual(history.liveness().state, "OK")
        finally:
            stop.set()
            worker.join(timeout=3)
            node.destroy_node()
            rclpy.shutdown()
            child.join(timeout=3)
            if child.is_alive():
                child.terminate()
                child.join()


if __name__ == "__main__":
    unittest.main()
