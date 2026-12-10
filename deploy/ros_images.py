"""Decode ROS Image pixel layout without starting the policy preprocessor."""

import numpy as np

DEPTH_ENCODINGS = {"16UC1": ("u2", 0.001), "32FC1": ("f4", 1.0)}


def image_array(image, dtype, channels=1) -> np.ndarray:
    """View pixels with the sender's row padding and byte order."""
    height, width, step = image.height, image.width, image.step
    pixel_size = dtype.itemsize * channels
    if height <= 0 or width <= 0 or step < width * pixel_size or len(image.data) != height * step:
        raise ValueError("image height, width, step and payload length disagree")
    return np.ndarray(
        (height, width, channels), dtype=dtype, buffer=memoryview(image.data),
        strides=(step, pixel_size, dtype.itemsize),
    )


def raw_depth_image(image) -> tuple[np.ndarray, float]:
    if image.encoding not in DEPTH_ENCODINGS:
        raise ValueError(f"unsupported depth encoding {image.encoding!r}")
    kind, meters_per_unit = DEPTH_ENCODINGS[image.encoding]
    dtype = np.dtype((">" if image.is_bigendian else "<") + kind)
    return image_array(image, dtype)[:, :, 0], meters_per_unit
