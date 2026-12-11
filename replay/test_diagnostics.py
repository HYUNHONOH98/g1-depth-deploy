import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from replay.dashboard import WINDOW_TICKS, _finite_lists, window_start
from replay.depth_cloud import DepthCloud, _camera_points, camera_streams
from replay.export import _overlay
from replay.telemetry import _elapsed_ms, _hertz
from replay.trace import Trace


class TestDiagnostics(unittest.TestCase):
    def test_joint_dashboard_window_keeps_playhead_and_missing_limits(self):
        self.assertEqual(window_start(0, 128), 0)
        self.assertEqual(window_start(520, 1400), 250)
        last_start = window_start(1399, 1400)
        self.assertEqual(last_start + WINDOW_TICKS, 1400)
        self.assertEqual(_finite_lists(np.array([[-0.3, np.nan, np.inf]])), [[-0.3, None, None]])

    def test_cropped_depth_projects_to_optical_rays_and_far_clip_has_no_hit(self):
        camera = DepthCloud(SimpleNamespace(camera_frames=[], manifest={"camera": {
            "parent_link": "torso_link", "offset_m": [0, 0, 0], "rpy_deg": [0, 0, 0],
            "raster_hw": [4, 6], "crop_tblr": [1, 0, 2, 0], "fov_deg": [90, 90],
            "near_m": 0.3, "far_m": 3.0,
        }}))
        image = np.array([[(1.3 - 0.3) / (3.0 - 0.3) - 0.5, 0.5]])
        hit = camera._policy_points(image, np.array([0.5, 0.5, 0.5, 0.5]))
        expected = [1.3 * 2 * (3 / 6 - 0.5), 1.3 * 2 * (2.5 / 4 - 0.5), 1.3]
        np.testing.assert_allclose(hit, [expected], atol=1e-6)
        np.testing.assert_allclose(camera.orientation @ [0, 0, 1], [1, 0, 0])
        near_far = (2.99 - 0.3) / (3.0 - 0.3) - 0.5
        hits = camera._policy_points(np.array([[near_far, 0.5, np.nan]]), camera.fallback)
        np.testing.assert_allclose(hits[:, 2], [2.99], atol=1e-6)

    def test_rgb_pixels_land_at_their_depth_endpoints_and_invalid_pixels_are_skipped(self):
        depth = np.array([[2., 0., 9.], [np.nan, 4., 1.]])
        rgb = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
        k = np.array([[2., 0., 1.], [0., 4., 0.], [0., 0., 1.]])
        points, colors = _camera_points(depth, rgb, k, np.zeros(5), "plumb_bob")
        np.testing.assert_allclose(points, [[-1., 0., 2.], [0., 1., 4.], [0.5, 0.25, 1.]])
        np.testing.assert_array_equal(colors, rgb[[0, 1, 1], [0, 1, 2]])

    def test_named_cameras_keep_independent_depth_frames_and_mount_poses(self):
        camera = {"parent_link": "torso_link", "offset_m": [0, 0, 0], "rpy_deg": [0, 0, 0],
                  "raster_hw": [1, 1], "crop_tblr": [0, 0, 0, 0], "fov_deg": [90, 90],
                  "near_m": 0.1, "far_m": 2.5}
        with TemporaryDirectory() as directory:
            paths = []
            for name, depth in (("upper", 2.0), ("lower", 1.0)):
                path = Path(directory) / f"rgbd_{1:019d}_{name}.npz"
                np.savez(path, depth=[[depth]], depth_scale=1., rgb_jpeg=np.empty(0, np.uint8),
                         intrinsics=np.eye(3), distortion=np.zeros(5), distortion_model="plumb_bob")
                paths.append(path)
            trace = SimpleNamespace(camera_frames=sorted(paths), at_tick=lambda stamp: 0, manifest={"cameras": {
                "upper": dict(camera, rpy_deg=[0, -60, 0], offset_m=[0, 0, .06]),
                "lower": dict(camera, rpy_deg=[0, 20, 0]),
            }})
            upper, lower = camera_streams(trace)
            frame = {"tick_ns": 1}
            np.testing.assert_allclose(upper.sample(0, frame).points, [[0., 0., 2.]])
            np.testing.assert_allclose(lower.sample(0, frame).points, [[0., 0., 1.]])
            up_origin, up_rotation = upper.mount_pose(np.zeros(3), np.eye(3))
            low_origin, low_rotation = lower.mount_pose(np.zeros(3), np.eye(3))
            self.assertGreater((up_origin + up_rotation @ np.array([0., 0., 2.]))[2], 0.)
            self.assertLess((low_origin + low_rotation @ np.array([0., 0., 1.]))[2], 0.)

    def test_overlay_keeps_the_nearest_color_and_respects_robot_occlusion(self):
        view = SimpleNamespace(pos=np.zeros(3), forward=np.array([0., 0., 1.]), up=np.array([0., -1., 0.]),
                               frustum_near=0.1, frustum_far=10., frustum_top=0.1, frustum_bottom=-0.1,
                               frustum_center=0.)
        image = np.zeros((8, 8, 3), np.uint8)
        depth = np.full((8, 8), 5.)
        depth[4, 5] = 0.5
        _overlay(image, depth, view, np.array([[0., 0., 3.], [0., 0., 2.]]),
                 np.array([[255, 0, 0], [0, 255, 0]], np.uint8))
        np.testing.assert_array_equal(image[4, 4], [0, 255, 0])
        np.testing.assert_array_equal(image[4, 5], [0, 0, 0])

    def test_policy_replay_uses_selected_tick_and_camera_even_with_rgbd_available(self):
        metadata = {"parent_link": "torso_link", "offset_m": [0, 0, 0], "rpy_deg": [0, 0, 0],
                    "raster_hw": [1, 1], "crop_tblr": [0, 0, 0, 0], "fov_deg": [90, 90],
                    "near_m": 0.1, "far_m": 2.5}
        with TemporaryDirectory() as directory:
            path = Path(directory) / f"rgbd_{1:019d}_upper.npz"
            np.savez(path, depth=[[2.0]], depth_scale=1.0, rgb_jpeg=np.empty(0, np.uint8), intrinsics=np.eye(3),
                     distortion=np.zeros(5), distortion_model="plumb_bob")
            trace = Trace.__new__(Trace)
            trace.camera_frames = [path]
            trace.tick_ns = np.array([1, 20_000_001])
            trace.depth_input = "depth"
            trace.manifest = {"cameras": {"upper": dict(metadata, policy_channel=0),
                                          "lower": dict(metadata, policy_channel=1)}}
            upper, lower = camera_streams(trace)
            frame = {"tick_ns": trace.tick_ns[1], "inference_ran": True,
                     "backbone_in_depth": np.array([[[0.0]], [[0.25]]])}
            self.assertEqual(upper.sample(1, frame).pose_index, 0)
            for camera, expected_z, expected_gray in ((upper, 1.3, 127), (lower, 1.9, 191)):
                sample = camera.sample_policy(1, frame, preview=True)
                self.assertEqual(sample.pose_index, 1)
                np.testing.assert_allclose(sample.points, [[0, 0, expected_z]])
                np.testing.assert_array_equal(sample.image, [[expected_gray]])

    def test_missing_stamps_and_dropped_tick_gaps_produce_correct_metrics(self):
        np.testing.assert_allclose(_elapsed_ms(np.array([4_000_000, 20]), np.array([1_000_000, 0])), [3, np.nan])
        np.testing.assert_allclose(_hertz(np.array([0, 20_000_000, 60_000_000]), count=np.array([0, 1, 3])),
                                   [np.nan, 50, 50])
