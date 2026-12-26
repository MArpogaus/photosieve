# %% Description
"""Exposure: the share of the pixels that are neither black nor white."""

# %% Imports
from collections.abc import Callable

import numpy as np
from PIL import Image

from photosieve.photos import Photo, read_image

# %% Globals
VERSION = 1
INPUTS = ("version",)
SIZE = 512
LUMA = np.array([0.299, 0.587, 0.114], np.float32)
BLACK, WHITE = 0.03, 0.97


# %% Public functions
def load() -> Callable[[Photo], float]:
    """Return the extractor."""
    return exposure


def exposure(photo: Photo) -> float:
    """Return 1 minus the larger share of clipped pixels, dark or bright."""
    img = read_image(photo.path, SIZE)
    img.thumbnail((SIZE, SIZE), Image.Resampling.BILINEAR)
    gray = np.asarray(img, np.float32) / 255 @ LUMA
    return 1 - float(max((gray < BLACK).mean(), (gray > WHITE).mean()))
