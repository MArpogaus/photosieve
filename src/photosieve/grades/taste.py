# %% Description
"""Taste grade: how much a photo is like the photos that the user likes."""

# %% Imports
import numpy as np
import pandas as pd

# %% Globals
MEASURES = ["sharpness", "exposure"]


# %% Public functions
def inputs(table: pd.DataFrame) -> np.ndarray:
    """Return the input rows of the model: the embedding and the measured grades."""
    return np.hstack([np.stack(table["embedding"]), table[MEASURES].astype(float)])


def taste(table: pd.DataFrame, model: dict[str, list[float]]) -> pd.Series:
    """Return the percentile of the score of a linear model for each photo."""
    known = table[table["embedding"].notna()]
    if known.empty:
        return pd.Series(np.nan, index=table.index)
    scaled = (inputs(known) - np.array(model["mean"])) / np.array(model["scale"])
    score = pd.Series(scaled @ np.array(model["weights"]), index=known.index)
    return (score.rank(pct=True) * 100).reindex(table.index)
