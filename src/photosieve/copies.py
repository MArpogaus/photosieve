# %% Description
"""Strict copies: photos of one year that show the same picture.

Two photos are linked when their cosine similarity is at least ``cos``,
their aspect ratios differ by at most 1 %, as stored, and their capture
times differ by at most 2 s: a rotated copy or another shot of the same
scene is no strict copy. The linked photos form a group. Its keeper is the
photo with the most pixels, then the smallest fileid. A member that
reaches the keeper only through a chain, with a cosine to the keeper below
``cos``, is left out.
"""

# %% Imports
import numpy as np
import pandas as pd
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from photosieve.motives import pairs

# %% Globals
ASPECT = 0.01
SAME_S = 2


# %% Public functions
def copies(meta: pd.DataFrame, emb: np.ndarray, cos: float) -> np.ndarray:
    """Return the keeper of each strict copy of one year.

    Only photos of one run without a gap of more than ``SAME_S`` can link, so
    each run is compared on its own.

    Parameters
    ----------
    meta : pd.DataFrame
        Columns ``fileid``, ``epoch``, ``w`` and ``h``, sorted by ``epoch``.
    emb : np.ndarray
        L2-normalized embeddings in the same row order.
    cos : float
        Smallest cosine similarity of two copies.

    Returns
    -------
    np.ndarray
        Per row the row of its keeper, or -1. A row has a keeper when it is in
        its group, its ``cos`` to the keeper reaches ``cos``, it lies within
        ``SAME_S`` of the keeper and it has fewer pixels than the keeper.
    """
    fileid = meta["fileid"].to_numpy()
    w, h = meta["w"].to_numpy(np.int64), meta["h"].to_numpy(np.int64)
    epoch = meta["epoch"].to_numpy(dtype=float)
    ratio = np.where((w > 0) & (h > 0), w / np.maximum(h, 1), np.nan)
    pix = w * h
    keeper = np.full(len(fileid), -1, np.int64)
    gaps = np.flatnonzero(np.diff(epoch) > SAME_S) + 1
    for start, stop in zip([0, *gaps], [*gaps, len(fileid)], strict=True):
        if stop - start < 2:
            continue
        run = np.arange(start, stop)

        def similar(rows: slice, run: np.ndarray = run) -> np.ndarray:
            a, b = ratio[run[rows], None], ratio[None, run]
            same = np.abs(epoch[run[rows], None] - epoch[None, run]) <= SAME_S
            return same & (np.abs(a - b) <= ASPECT * np.maximum(a, b))

        src, dst = pairs(emb[run], cos - 1e-5, similar)
        graph = coo_array(
            (np.ones(len(src), dtype=np.int8), (src, dst)), shape=(len(run),) * 2
        )
        _, comp = connected_components(graph, directed=False)
        order = np.lexsort((fileid[run], -pix[run]))
        _, first = np.unique(comp[order], return_index=True)
        top = run[order[first][comp]]
        near = np.abs(epoch[run] - epoch[top]) <= SAME_S
        near &= np.einsum("ij,ij->i", emb[run], emb[top]) >= cos - 1e-5
        copy = near & (pix[run] < pix[top])
        keeper[run[copy]] = top[copy]
    return keeper
