# %% Description
"""Exposure grade: the share of the picture with detail."""

# %% Imports
import pandas as pd


# %% Public functions
def exposure(table: pd.DataFrame) -> pd.Series:
    """Return the percentage of pixels that are not clipped."""
    return table["exposure"].astype(float) * 100
