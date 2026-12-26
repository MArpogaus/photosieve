# %% Description
"""Smile grade: the share of the readable faces that smile."""

# %% Imports
import numpy as np
import pandas as pd


# %% Public functions
def smile(table: pd.DataFrame, min_smile: float) -> pd.Series:
    """Return the percentage of smiling faces, missing without a readable face."""

    def share(faces: object) -> float:
        read = [face for face in faces if face] if isinstance(faces, list) else []
        return (
            100 * float(np.mean([s >= min_smile for _, s in read])) if read else np.nan
        )

    return table["faces"].map(share).astype(float)
