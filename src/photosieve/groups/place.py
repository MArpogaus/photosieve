# %% Description
"""Place: photos within some kilometers of a common center."""

# %% Imports
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

# %% Globals
EARTH_KM = 6371.0088
CELL_DEG = 0.02


# %% Public functions
def distance_km(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Return the great circle distance of positions of latitude and longitude."""
    lat_a, lon_a = np.moveaxis(np.radians(a), -1, 0)
    lat_b, lon_b = np.moveaxis(np.radians(b), -1, 0)
    h = np.sin((lat_b - lat_a) / 2) ** 2
    h += np.cos(lat_a) * np.cos(lat_b) * np.sin((lon_b - lon_a) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def place(table: pd.DataFrame, radius_km: float) -> pd.Series:
    """Label the place of each photo with the smallest id of its own photos.

    The cells of about 2 km with own photos on the most days become centers,
    unless a center lies within ``radius_km``. Each photo joins the closest
    center. A photo of another person joins only within ``radius_km``.
    """
    label = pd.Series(pd.NA, index=table.index, name="place", dtype=object)
    found = table[table["lat"].notna() & table["lon"].notna()]
    own = found[found["own"]]
    cell = [np.floor(own[c] / CELL_DEG).rename(c) for c in ("lat", "lon")]
    cells = own.groupby(cell).agg(
        days=("day", "nunique"), y=("lat", "median"), x=("lon", "median")
    )
    centers = []
    ordered = cells.sort_values("days", ascending=False, kind="stable")
    for center in ordered[["y", "x"]].to_numpy():
        if all(distance_km(center, other) > radius_km for other in centers):
            centers.append(center)
    if not centers:
        return label
    tree = BallTree(np.radians(centers), metric="haversine")
    radians, nearest = tree.query(np.radians(found[["lat", "lon"]].to_numpy()))
    near = pd.Series(nearest[:, 0], index=found.index)
    near = near[found["own"] | (radians[:, 0] * EARTH_KM <= radius_km)]
    first = near[found["own"].reindex(near.index)].index.to_series()
    names = first.groupby(near.reindex(first.index)).min()
    label[near.index] = near.map(names).to_numpy()
    return label
