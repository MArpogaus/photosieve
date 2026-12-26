"""Shared fixtures: one synthetic library and its rated table per worker."""

import sqlite3
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import simulations

from photosieve.config import read_config
from photosieve.features import FEATURES, embedding
from photosieve.main import extract, rate
from photosieve.photos import read_photos
from photosieve.store import open_store

THUMB = 12


def thumb(pixels: np.ndarray) -> np.ndarray:
    """Stand in for the vision model: the colors of a small picture."""
    step = embedding.SIZE // THUMB
    small = pixels[0, :, step // 2 :: step, step // 2 :: step]
    return small.reshape(1, -1) + 0.3


@pytest.fixture(scope="session", autouse=True)
def no_models() -> Iterator[None]:
    """Replace the features that need a model file."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            embedding, "load", lambda weights: lambda p: embedding.embedding(p, thumb)
        )
        patch.setattr(
            FEATURES["faces"], "load", lambda **files: lambda p: np.zeros(0, np.float32)
        )
        yield


@pytest.fixture(scope="session")
def library(tmp_path_factory) -> tuple[Path, dict]:
    """Synthetic library with 3 trips per year, and its truth."""
    path = tmp_path_factory.mktemp("library")
    return path, simulations.warm_taste(path, trips_per_year=3)


@pytest.fixture(scope="session")
def photos(library) -> pd.DataFrame:
    """The photo table of the library."""
    return read_photos(library[0] / "photos.tsv")


@pytest.fixture(scope="session")
def store(library, photos) -> Iterator[sqlite3.Connection]:
    """A store with all features of the library."""
    con = open_store(library[0] / "store.sqlite")
    extract(photos, con, list(FEATURES), read_config(None))
    yield con
    con.close()


@pytest.fixture(scope="session")
def rated(photos, store) -> pd.DataFrame:
    """The library with its groups and grades."""
    return rate(photos, store, read_config(None), None)
