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

    Neighbors in time join when at most ``gap_s`` seconds lie between them and
    their hashes or their embeddings are close. A scene stays inside one motif. A
    photo without a time has no scene.
    """
    label = pd.Series(pd.NA, index=table.index, name="scene", dtype=object)
    dated = table[table["taken"].notna() & table["embedding"].notna()]
    if dated.empty:
        return label
    dated = dated.sort_index().sort_values("taken", kind="stable")
    emb = np.stack(dated["embedding"])
    dhash = dated["dhash"].to_numpy(np.int64).view(np.uint64)
    close = dated["taken"].diff().dt.total_seconds().to_numpy()[1:] <= gap_s
    alike = np.bitwise_count(dhash[1:] ^ dhash[:-1]) <= max_hamming
    alike |= np.einsum("ij,ij->i", emb[1:], emb[:-1]) >= min_cos
    moment = np.cumsum(np.r_[True, ~(close & alike)])
    ids = dated.index.to_series()
    label[dated.index] = ids.groupby([moment, dated["motif"]]).transform("min")
    return label
