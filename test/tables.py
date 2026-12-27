"""Small photo tables for the tests of the groups and grades."""

import numpy as np
import pandas as pd

from photosieve.photos import FACE, VECTOR

COLUMNS = {
    "version": "1",
    "path": "x.jpg",
    "taken": pd.NaT,
    "day": pd.NaT,
    "lat": np.nan,
    "lon": np.nan,
    "width": 4000.0,
    "height": 3000.0,
    "own": True,
    "liked": False,
    "embedding": None,
    "dhash": 0,
    "sharpness": 1.0,
    "exposure": 0.9,
    "faces": None,
    "place": pd.NA,
    "trip": pd.NA,
    "motif": pd.NA,
    "scene": pd.NA,
}


def vector(degrees: float) -> np.ndarray:
    """Return a vector of length 1; its angle sets the cosine similarity."""
    angle = np.radians(degrees)
    return np.array([np.cos(angle), np.sin(angle)], np.float32)


def table(rows: list[dict]) -> pd.DataFrame:
    """Return a photo table with one row per dict and defaults for the rest."""
    full = [{**COLUMNS, "id": i, **row} for i, row in enumerate(rows, 1)]
    made = pd.DataFrame(full, columns=["id", *COLUMNS]).set_index("id")
    made["taken"] = pd.to_datetime(made["taken"])
    made["day"] = pd.to_datetime(made["day"]).fillna(made["taken"].dt.normalize())
    return made


def face(**values: float) -> np.ndarray:
    """Return the feature value of one face; ``angle`` sets who it is."""
    defaults = {"width": 0.1, "height": 0.1, "score": 0.9, "yaw": 0.0, "smile": 0.0}
    known = {**dict.fromkeys(FACE, 0.0), **defaults, **values}
    who = np.zeros(VECTOR, np.float32)
    who[:2] = vector(known.pop("angle", 0.0))
    return np.r_[np.array([known[c] for c in FACE], np.float32), who]
