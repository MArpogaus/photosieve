# %% Description
"""Motif: photos that show the same thing.

The photos of one event form motifs by complete linkage: all photos of a motif
look alike. An event is one day, or one month of a trip. Photos of other events
of the year join when they are nearly the same picture. Of 464 photos matched at
0.95, 98 % lay in the same trip or day.
"""

# %% Imports
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform
from sklearn.metrics import pairwise_distances_argmin_min

# %% Globals
BLOCK = 1000
MAX_EVENT = 5000
ROUNDING = 1e-5


# %% Private helpers
def _events(known: pd.DataFrame) -> list[str]:
    day = known["day"].dt.strftime("%Y-%m-%d")
    block = known["day"].isna().cumsum() // MAX_EVENT
    return [
        f"undated {n}" if pd.isna(d) else d if pd.isna(t) else f"{t}/{d[:7]}"
        for t, d, n in zip(known["trip"], day, block, strict=True)
    ]


def _clusters(emb: np.ndarray, min_cos: float) -> np.ndarray:
    if len(emb) < 2:
        return np.zeros(len(emb), np.int64)
    distance = squareform(np.clip(1 - emb @ emb.T, 0, None), checks=False)
    tree = linkage(distance, method="complete")
    return fcluster(tree, 1 - min_cos + ROUNDING, criterion="distance")


def _linked(
    emb: np.ndarray, event: np.ndarray, cluster: np.ndarray, link_cos: float
) -> np.ndarray:
    number = np.unique(cluster, return_inverse=True)[1]
    pairs = [np.zeros((2, 0), np.int64)]
    for start in range(0, len(emb), BLOCK):
        near = emb[start : start + BLOCK] @ emb.T >= link_cos - ROUNDING
        near &= event[start : start + BLOCK, None] != event[None]
        row, other = np.nonzero(near)
        pairs.append(np.unique(number[[row + start, other]], axis=1))
    row, other = np.concatenate(pairs, axis=1)
    size = number.max(initial=-1) + 1
    graph = coo_array((np.ones(len(row)), (row, other)), shape=(size, size))
    return connected_components(graph, directed=False)[1][number]


# %% Public functions
def motif(table: pd.DataFrame, min_cos: float, link_cos: float) -> pd.Series:
    """Label the motif of each photo with its smallest id.

    The photos of a motif have a cosine similarity of at least ``min_cos`` to each
    other. Motifs of other events of a year join at ``link_cos``. A photo
    without a day joins the motif of the closest other photo at ``link_cos``.
    The others without a day form motifs among themselves, in blocks of
    ``MAX_EVENT`` photos that limit the memory.
    """
    label = pd.Series(pd.NA, index=table.index, name="motif", dtype=object)
    known = table.dropna(subset=["embedding"]).sort_index()
    if known.empty:
        return label
    emb = known["embedding"]
    dated = known["day"].notna()
    event = pd.Series(_events(known), index=known.index)
    for ids in known.groupby(event).groups.values():
        cluster = _clusters(np.stack(emb[ids]), min_cos)
        label[ids] = ids.to_series().groupby(cluster).transform("min")
    for ids in known.groupby(known["day"].dt.year.fillna(0)).groups.values():
        own = pd.factorize(event[ids])[0]
        whole = _linked(np.stack(emb[ids]), own, label[ids].astype(str), link_cos)
        label[ids] = ids.to_series().groupby(whole).transform("min")
    if dated.any() and not dated.all():
        row, away = pairwise_distances_argmin_min(
            np.stack(emb[~dated]), np.stack(emb[dated]), metric="cosine"
        )
        joins = away <= 1 - link_cos + ROUNDING
        bare, others = known.index[~dated], known.index[dated]
        label[bare[joins]] = label[others[row[joins]]].to_numpy()
        label[known.index] = known.index.to_series().groupby(label).transform("min")
    return label
