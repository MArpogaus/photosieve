# %% Description
"""Smile grade: the share of the people who smile."""

# %% Imports
import pandas as pd

from photosieve.grades.share import share


# %% Public functions
def smile(table: pd.DataFrame, min_smile: float, min_size: float) -> pd.Series:
    """Return the percentage per photo, missing for a scene without a face."""
    return share(table, lambda f: f["smile"] >= min_smile, min_size)
