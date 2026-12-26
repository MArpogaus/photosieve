# %% Description
"""Exposure: 1 minus the larger share of the pixels, black or white."""

# %% Imports
from collections.abc import Callable

from photosieve.photos import Photo, read_gray

# %% Globals
VERSION = 1
INPUTS = ("version",)
SIZE = 512
BLACK, WHITE = 0.03, 0.97


# %% Public functions
def load() -> Callable[[Photo], float]:
    """Return the extractor."""
    return exposure


def exposure(photo: Photo) -> float:
    """Return 1 minus the larger share of clipped pixels, dark or bright."""
    gray = read_gray(photo.path, SIZE)
    return 1 - float(max((gray < BLACK).mean(), (gray > WHITE).mean()))
