# %% Description
"""Duplicate: the same picture in another file.

In a library with 73,000 photos, all 121 matches of dated photos with these limits
lay in the same trip or day. Two frames of one burst can pass too. So a duplicate is
a hint, and no proof that the files are equal.
"""

# %% Imports
import numpy as np
import pandas as pd

# %% Globals
COLUMNS = ["duplicate", "duplicate_source"]
BLOCK = 1000


# %% Private helpers
def _pairs(
    dhash: np.ndarray, emb: np.ndarray, max_hamming: int, min_cos: float
) -> np.ndarray:
    found = [np.zeros((2, 0), np.int64)]
    for start in range(0, len(dhash), BLOCK):
        ahead = dhash[start:]
        near = np.bitwise_count(ahead[:BLOCK, None] ^ ahead[None]) <= max_hamming
        first, second = np.stack(np.nonzero(np.triu(near, 1))) + start
        same = np.einsum("ij,ij->i", emb[first], emb[second]) >= min_cos
        found.append(np.stack([first[same], second[same]]))
    return np.concatenate(found, axis=1)


def _source(copy: pd.DataFrame, original: pd.DataFrame, gap_s: float) -> np.ndarray:
    apart = copy["taken"].to_numpy() - original["taken"].to_numpy()
    seconds = np.abs(apart / np.timedelta64(1, "s"))
    return np.select(
        [np.isnan(seconds), seconds <= gap_s], ["undated", "time"], "other"
    )


# %% Public functions
def duplicate(
    table: pd.DataFrame,
    max_hamming: int,
    min_cos: float,
    max_aspect: float,
    gap_s: float,
) -> pd.DataFrame:
    """Give each copy the id of its original, and tell how the times agree.

    An original is an own photo with the most pixels, then one with a time, then
    the smallest id. Each copy matches its original directly in hash, embedding
    and aspect ratio, so copies form no chains. ``duplicate_source`` is ``time``
    for times within ``gap_s`` seconds, ``undated`` or ``other``.
    An unknown size does not exclude a match.
    """
    found = pd.DataFrame(pd.NA, index=table.index, columns=COLUMNS, dtype=object)
    known = table.dropna(subset=["embedding", "dhash"])
    if known.empty:
        return found
    pixels = (known["width"] * known["height"]).fillna(0)
    rank = known.assign(pixels=pixels, dated=known["taken"].notna())
    rank = rank.sort_index().sort_values(
        ["own", "pixels", "dated"], ascending=False, kind="stable"
    )
    emb = np.stack(rank["embedding"])
    aspect = np.log((rank["width"] / rank["height"]).to_numpy(float))
    dhash = rank["dhash"].to_numpy(np.int64).view(np.uint64)
    first, second = _pairs(dhash, emb, max_hamming, min_cos)
    same = ~(np.abs(aspect[first] - aspect[second]) > max_aspect)
    same &= rank["own"].to_numpy()[first]
    original = np.full(len(rank), -1)
    for a, b in zip(first[same], second[same], strict=True):
        if original[a] < 0 and original[b] < 0:
            original[b] = a
    copy = np.flatnonzero(original >= 0)
    source = _source(rank.iloc[copy], rank.iloc[original[copy]], gap_s)
    ids = rank.index
    found.loc[ids[copy], "duplicate"] = ids[original[copy]].to_numpy()
    found.loc[ids[copy], "duplicate_source"] = source
    return found
