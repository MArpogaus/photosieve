# %% Description
"""Exposure grade: 100 minus the larger share of the pixels, black or white."""

# %% Imports
import pandas as pd


# %% Public functions
def exposure(table: pd.DataFrame) -> pd.Series:
    """Return the exposure of each photo as a percentage."""
    return table["exposure"].astype(float) * 100
