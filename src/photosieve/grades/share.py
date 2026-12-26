# %% Description
"""Share: how many of the people in a scene pass a test in each shot."""

# %% Imports
import numpy as np
import pandas as pd

from photosieve.photos import read_faces


# %% Public functions
def share(table: pd.DataFrame, test: str, min_size: float) -> pd.Series:
    """Return the percentage of the people that pass ``test``, a query on ``FACE``.

    The shot with the most readable faces says how many people a scene has. So a
    person whose face is missing in a shot does not pass there. A face smaller than
    ``min_size`` of the largest one in the scene is in the background and does not
    count. The grade is missing when no shot has a face.
    """
    faces, _ = read_faces(table["faces"])
    scene = table["scene"].astype(object)
    scene = scene.where(scene.notna(), table.index.to_series()).astype(str)
    faces = faces.dropna(subset=["yaw"])
    size = np.sqrt(faces["width"] * faces["height"])
    largest = size.groupby(faces["id"].map(scene)).transform("max")
    faces = faces[size >= min_size * largest]
    count = faces.groupby("id").size().reindex(table.index, fill_value=0)
    good = faces.query(test).groupby("id").size().reindex(table.index, fill_value=0)
    people = count.groupby(scene).transform("max")
    return (100 * good / people.where(people > 0)).where(table["faces"].notna())
