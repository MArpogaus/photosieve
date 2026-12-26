# %% Description
"""Difference hash: 64 bits that copies of one picture share."""

# %% Imports
from collections.abc import Callable

import numpy as np
from PIL import Image

from photosieve.photos import Photo, read_image

# %% Globals
VERSION = 1
INPUTS = ("version",)
SIZE = 512


# %% Public functions
def load() -> Callable[[Photo], int]:
    """Return the extractor."""
    return dhash


def dhash(photo: Photo) -> int:
    """Return the hash as a signed 64-bit number, as SQLite stores it.

    A bit says whether a pixel of the 9x8 gray picture is brighter than its
    left neighbor.
    """
    img = read_image(photo.path, SIZE)
    img.thumbnail((SIZE, SIZE), Image.Resampling.BILINEAR)
    small = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    gray = np.asarray(small, np.int16)
    bits = np.packbits(gray[:, 1:] > gray[:, :-1])
    return int.from_bytes(bits.tobytes(), "big", signed=True)
