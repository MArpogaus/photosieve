# %% Description
"""Scene: several shots of one moment that look alike."""

# %% Imports
import numpy as np
import pandas as pd


# %% Public functions
def scene(
    table: pd.DataFrame, gap_s: float, max_hamming: int, min_cos: float
) -> pd.Series:
    """Label the scene of each photo with its smallest id.

    Two shots of one motif that follow each other join when at most ``gap_s``
    seconds lie between them and their hashes or their embeddings are close. Shots of
    another motif in between do not matter. A photo without a time has no scene.
    """
    label = pd.Series(pd.NA, index=table.index, name="scene", dtype=object)
    dated = table.dropna(subset=["taken", "embedding", "dhash"])
    if dated.empty:
        return label
    dated = dated.sort_index().sort_values(["motif", "taken"], kind="stable")
    emb = np.stack(dated["embedding"])
    dhash = dated["dhash"].to_numpy(np.int64).view(np.uint64)
    close = dated["taken"].diff().dt.total_seconds().to_numpy()[1:] <= gap_s
    alike = np.bitwise_count(dhash[1:] ^ dhash[:-1]) <= max_hamming
    alike |= np.einsum("ij,ij->i", emb[1:], emb[:-1]) >= min_cos
    close &= dated["motif"].to_numpy()[1:] == dated["motif"].to_numpy()[:-1]
    start = np.r_[True, ~(close & alike)]
    ids = dated.index.to_series()
    label[dated.index] = ids.groupby(np.cumsum(start)).transform("min")
    return label
