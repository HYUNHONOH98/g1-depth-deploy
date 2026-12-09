import struct
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from deploy.depth import CAMERA_SHAPE, FAR_M, NEAR_M, POLICY_SHAPE, decode_image, php_tensor


class DepthContractTest(unittest.TestCase):
    def test_millimeters_with_big_endian_and_padding(self):
        message = SimpleNamespace(
            height=2, width=2, step=6, is_bigendian=True, encoding="16UC1",
            data=struct.pack(">HHHHHH", 300, 3000, 65535, 1000, 0, 65535),
        )
        np.testing.assert_allclose(decode_image(message), [[0.3, 3.0], [1.0, 0.0]])
        message.data = message.data[:-1]
        with self.assertRaises(ValueError):
            decode_image(message)

    def test_meters_decode_without_changing_scale(self):
        message = SimpleNamespace(
            height=1, width=2, step=8, is_bigendian=False, encoding="32FC1", data=struct.pack("<ff", 0.5, 2.0),
        )
        np.testing.assert_array_equal(decode_image(message), [[0.5, 2.0]])

    def test_shape_encoding_and_invalid_pixel_fill(self):
        for value, expected in ((0.0, 0.5), (np.nan, 0.5), (NEAR_M, -0.5), (FAR_M, 0.5)):
            frame = php_tensor(np.full((240, 424), value, dtype=np.float32))
            self.assertEqual(frame.shape, POLICY_SHAPE)
            self.assertEqual(frame.dtype, np.float32)
            self.assertEqual(frame.nbytes, 20184)
            np.testing.assert_allclose(frame, expected, atol=1e-6)

    def test_php_crop_is_applied_at_the_camera_resolution(self):
        view = np.full(CAMERA_SHAPE, 1.0, dtype=np.float32)
        view[:2] = 3.0
        view[:, :4] = 3.0
        view[:, -4:] = 3.0
        full_raster = view.repeat(4, axis=0).repeat(4, axis=1)
        np.testing.assert_allclose(php_tensor(full_raster), (1.0 - NEAR_M) / (FAR_M - NEAR_M) - 0.5, atol=1e-6)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
