# %% Description
"""Sharpness: the log variance of the Laplacian."""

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


# %% Public functions
def load() -> Callable[[Photo], float]:
    """Return the extractor."""
    return sharpness


def sharpness(photo: Photo) -> float:
    """Return the sharpness of a photo; higher is sharper."""
    img = read_image(photo.path, SIZE)
    img.thumbnail((SIZE, SIZE), Image.Resampling.BILINEAR)
    gray = np.asarray(img, np.float32) / 255 @ LUMA
    edges = 4 * gray[1:-1, 1:-1]
    edges -= gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
    return float(np.log(edges.var() + 1e-8))
