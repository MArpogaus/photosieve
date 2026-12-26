# %% Description
"""Sharpness: the log variance of the Laplacian."""

# %% Imports
from collections.abc import Callable

import numpy as np

from photosieve.photos import Photo, read_gray

# %% Globals
VERSION = 1
INPUTS = ("version",)
SIZE = 512


# %% Public functions
def load() -> Callable[[Photo], float]:
    """Return the extractor."""
    return sharpness


def sharpness(photo: Photo) -> float:
    """Return the sharpness of a photo; higher is sharper."""
    gray = read_gray(photo.path, SIZE)
    if min(gray.shape) < 3:
        raise ValueError("the picture is too small")
    edges = 4 * gray[1:-1, 1:-1]
    edges -= gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
    return float(np.log(edges.var() + 1e-8))
