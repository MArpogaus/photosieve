# %% Description
"""Motif: photos that show the same thing.

The photos of one event form motifs by complete linkage: all photos of a motif
look alike. An event is one day, or one month of a trip. Photos of other events
of the year join when they are nearly the same picture.
"""

# %% Imports
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform

# %% Globals
BLOCK = 1000
ROUNDING = 1e-5


# %% Private helpers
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


def _closest(emb: np.ndarray, others: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    best = [
        (cos.argmax(axis=1), cos.max(axis=1))
        for start in range(0, len(emb), BLOCK)
        for cos in [emb[start : start + BLOCK] @ others.T]
    ]
    rows, cos = zip(*best, strict=True)
    return np.concatenate(rows), np.concatenate(cos)


# %% Public functions
def motif(table: pd.DataFrame, min_cos: float, link_cos: float) -> pd.Series:
    """Label the motif of each photo with its smallest id.

    The photos of a motif have a cosine similarity of at least ``min_cos`` to each
    other. Motifs of other events of a year join at ``link_cos``. A photo
    without a day joins the motif of the closest other photo at ``link_cos``.
    The others without a day form motifs among themselves.
    """
    label = pd.Series(pd.NA, index=table.index, name="motif", dtype=object)
    known = table[table["embedding"].notna()]
    if known.empty:
        return label
    emb = pd.Series(list(np.stack(known["embedding"])), index=known.index)
    day = known["day"].dt.strftime("%Y-%m-%d")
    event = pd.Series(
        [
            d if pd.isna(t) else f"{t}/{d[:7]}"
            for t, d in zip(known["trip"], day, strict=True)
        ],
        index=known.index,
    )
    dated = known.index[known["day"].notna()]
    bare = known.index[known["day"].isna()]
    for ids in [*known.loc[dated].groupby(event[dated]).groups.values(), bare]:
        cluster = _clusters(np.stack(emb[ids]), min_cos) if len(ids) else []
        first = ids.to_series().groupby(cluster).transform("min")
        label[ids] = first
    for ids in known.loc[dated].groupby(known["day"].dt.year).groups.values():
        own = pd.factorize(event[ids])[0]
        whole = _linked(np.stack(emb[ids]), own, label[ids].astype(str), link_cos)
        label[ids] = ids.to_series().groupby(whole).transform("min")
    if len(bare) and len(dated):
        row, cos = _closest(np.stack(emb[bare]), np.stack(emb[dated]))
        joins = cos >= link_cos - ROUNDING
        label[bare[joins]] = label[dated[row[joins]]].to_numpy()
    return label
