# %% Description
"""Strict copies: photos of one year that show the same picture.

A photo is a copy of a photo with more pixels when their cosine similarity
is at least ``cos``, their aspect ratios differ by at most 1 %, as stored,
and their capture times differ by at most 2 s: a rotated copy or another
shot of the same scene is no strict copy. Its keeper is the largest of
these photos that is no copy itself, then the one with the smallest fileid.
"""

# %% Imports
import numpy as np
import pandas as pd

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
        Per row the row of its keeper, or -1.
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

        def larger(rows: slice, run: np.ndarray = run) -> np.ndarray:
            a, b = ratio[run[rows], None], ratio[None, run]
            same = np.abs(epoch[run[rows], None] - epoch[None, run]) <= SAME_S
            same &= pix[run[rows], None] < pix[None, run]
            return same & (np.abs(a - b) <= ASPECT * np.maximum(a, b))

        small, large = (run[side] for side in pairs(emb[run], cos - 1e-5, larger))
        top = ~np.isin(large, small)
        small, large = small[top], large[top]
        order = np.lexsort((-fileid[large], pix[large]))
        keeper[small[order]] = large[order]
    return keeper
