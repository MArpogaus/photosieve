# %% Description
"""Sharpness grade: the share of the library that is less sharp."""

# %% Imports
import pandas as pd


# %% Public functions
def sharpness(table: pd.DataFrame) -> pd.Series:
    """Return the percentile of the sharpness of each photo."""
    return table["sharpness"].astype(float).rank(pct=True) * 100
