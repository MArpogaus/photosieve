# %% Description
"""Eyes grade: the share of the readable faces with open eyes.

People narrow their eyes when they laugh, so a smiling face counts as open.
"""

# %% Imports
import numpy as np
import pandas as pd


# %% Public functions
def eyes(table: pd.DataFrame, max_blink: float, min_smile: float) -> pd.Series:
    """Return the percentage of open faces, missing without a readable face."""

    def share(faces: object) -> float:
        read = [face for face in faces if face] if isinstance(faces, list) else []
        is_open = [blink <= max_blink or smile >= min_smile for blink, smile in read]
        return 100 * float(np.mean(is_open)) if read else np.nan

    return table["faces"].map(share).astype(float)
