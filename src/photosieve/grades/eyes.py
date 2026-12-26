# %% Description
"""Eyes grade: the share of the people with open eyes who face the camera."""

# %% Imports
import pandas as pd

from photosieve.grades.share import share


# %% Public functions
def eyes(
    table: pd.DataFrame, max_blink: float, max_yaw: float, min_size: float
) -> pd.Series:
    """Return the percentage per photo, missing for a scene without a face."""
    return share(table, f"blink <= {max_blink} and abs(yaw) <= {max_yaw}", min_size)
