# %% Description
"""Place: photos within some kilometers of a common center."""

# %% Imports
import numpy as np
import pandas as pd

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
    """Label the place of each photo with a position.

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
    centers = np.zeros((0, 2))
    ordered = cells.sort_values("days", ascending=False, kind="stable")
    for center in ordered[["y", "x"]].to_numpy():
        if not (distance_km(center, centers) <= radius_km).any():
            centers = np.vstack([centers, center])
    if not len(centers):
        return label
    spots = found[["lat", "lon"]].to_numpy()
    near, km = np.zeros(len(spots), np.int64), np.full(len(spots), np.inf)
    for i, center in enumerate(centers):
        away = distance_km(spots, center)
        near, km = np.where(away < km, i, near), np.minimum(away, km)
    near = pd.Series(near, index=found.index)[found["own"] | (km <= radius_km)]
    first = near[found["own"].reindex(near.index)].index.to_series()
    names = first.groupby(near.reindex(first.index)).min()
    label[near.index] = near.map(names).to_numpy()
    return label
