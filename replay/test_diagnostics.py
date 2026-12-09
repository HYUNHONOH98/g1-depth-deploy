import unittest

import numpy as np

from replay.depth_rays import DepthRays
from replay.telemetry import _elapsed_ms, _hertz


class TestDiagnostics(unittest.TestCase):
    def test_cropped_depth_projects_to_optical_rays_and_far_clip_has_no_hit(self):
        camera = DepthRays({
            "parent_link": "torso_link", "offset_m": [0, 0, 0], "rpy_deg": [0, 0, 0],
            "raster_hw": [4, 6], "crop_tblr": [1, 0, 2, 0], "fov_deg": [90, 90],
            "near_m": 0.3, "far_m": 3.0,
        })
        image = np.array([[(1.3 - 0.3) / (3.0 - 0.3) - 0.5, 0.5]])
        hit = camera.hits(image, np.array([0.5, 0.5, 0.5, 0.5]), stride=1)
        expected = [1.3 * 2 * (3 / 6 - 0.5), 1.3 * 2 * (2.5 / 4 - 0.5), 1.3]
        np.testing.assert_allclose(hit, [expected], atol=1e-6)
        np.testing.assert_allclose(camera.orientation @ [0, 0, 1], [1, 0, 0])
        self.assertEqual(camera.frustum(camera.fallback).shape, (8, 2, 3))
        near_far = (2.99 - 0.3) / (3.0 - 0.3) - 0.5
        hits = camera.hits(np.array([[near_far, 0.5, np.nan]]), camera.fallback, stride=1)
        np.testing.assert_allclose(hits[:, 2], [2.99], atol=1e-6)

    def test_missing_stamps_and_dropped_tick_gaps_produce_correct_metrics(self):
        np.testing.assert_allclose(_elapsed_ms(np.array([4_000_000, 20]), np.array([1_000_000, 0])), [3, np.nan])
        np.testing.assert_allclose(_hertz(np.array([0, 20_000_000, 60_000_000]), count=np.array([0, 1, 3])),
                                   [np.nan, 50, 50])
