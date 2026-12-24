# %% Description
"""Motives: the photos of one event that show the same thing.

A motive is a complete-linkage cluster inside one event. Its photos have
a cosine similarity of at least ``tau`` to each other: a pair with exactly
``tau`` is one motive, with a tolerance of 1e-5 for float32 rounding. The
id of a motive is its smallest fileid, so it does not change when other
photos join.

Photos of different events with a cosine similarity of at least ``copy``
are copies of one photo. The motives that such links connect become one
motive.
"""

# %% Imports
from collections.abc import Callable

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import squareform

BLOCK = 1000


# %% Private helpers
def _trees(emb: np.ndarray, event: np.ndarray) -> list[tuple[np.ndarray, object]]:
    out = []
    for e in np.unique(event):
        rows = np.flatnonzero(event == e)
        tree = None
        if len(rows) > 1:
            dist = np.clip(1.0 - emb[rows] @ emb[rows].T, 0.0, None)
            tree = linkage(squareform(dist, checks=False), method="complete")
        out.append((rows, tree))
    return out


def _labels(fileid: np.ndarray, trees: list, tau: float) -> np.ndarray:
    out = np.zeros(len(fileid), dtype=np.int64)
    for rows, tree in trees:
        label = np.zeros(len(rows), dtype=np.int64)
        if tree is not None:
            label = fcluster(tree, t=1.0 - tau + 1e-5, criterion="distance")
        out[rows] = group_ids(fileid[rows], label)
    return out


def _merge_copies(
    fileid: np.ndarray,
    emb: np.ndarray,
    event: np.ndarray,
    label: np.ndarray,
    copy: float,
) -> np.ndarray:
    if len(fileid) == 0:
        return label
    _, node = np.unique(label, return_inverse=True)
    src, dst = pairs(emb, copy - 1e-5, lambda rows: event[rows, None] != event[None, :])
    src, dst = node[src], node[dst]
    size = node.max() + 1
    graph = coo_array(
        (np.ones(len(src), dtype=np.int8), (src, dst)), shape=(size, size)
    )
    _, comp = connected_components(graph, directed=False)
    return group_ids(fileid, comp[node])


# %% Public functions
def pairs(
    emb: np.ndarray,
    bound: float,
    allow: Callable[[slice], np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Return the row pairs with a cosine similarity of at least ``bound``.

    Parameters
    ----------
    emb : np.ndarray
        L2-normalized embeddings.
    bound : float
        Smallest cosine similarity of a pair.
    allow : Callable[[slice], np.ndarray]
        Maps a block of rows to a boolean matrix against all rows; only
        pairs where it is true count.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Row indices of both sides of each pair; a row pairs with itself.
    """
    emb = emb.astype(np.float32, copy=False)
    src, dst = [np.zeros(0, dtype=np.int64)], [np.zeros(0, dtype=np.int64)]
    for start in range(0, len(emb), BLOCK):
        rows = slice(start, start + BLOCK)
        hit = emb[rows] @ emb.T >= bound
        hit &= allow(rows)
        i, j = np.nonzero(hit)
        src.append(i + start)
        dst.append(j)
    return np.concatenate(src), np.concatenate(dst)


def group_ids(fileid: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Return the smallest fileid of the group of each photo."""
    unique, inverse = np.unique(group, return_inverse=True)
    low = np.full(len(unique), np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(low, inverse, fileid)
    return low[inverse]


def motives(
    fileid: np.ndarray,
    emb: np.ndarray,
    event: np.ndarray,
    tau: float,
    copy: float,
) -> np.ndarray:
    """Label the motives of one year.

    Parameters
    ----------
    fileid : np.ndarray
        Fileids.
    emb : np.ndarray
        L2-normalized embeddings in the same row order.
    event : np.ndarray
        Event label per row.
    tau : float
        Smallest cosine similarity inside a motive; a pair with exactly
        ``tau`` merges.
    copy : float
        Smallest cosine similarity of two photos of different events that
        make their motives one; a pair with exactly ``copy`` merges.

    Returns
    -------
    np.ndarray
        Per row the smallest fileid of its motive.
    """
    label = _labels(fileid, _trees(emb, event), tau)
    return _merge_copies(fileid, emb, event, label, copy)
