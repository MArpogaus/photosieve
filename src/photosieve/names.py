# %% Description
"""Names: who each face is, from the faces that already have a name.

A person keeps the name through the shots of a scene. A track holds the faces of
one person in one scene, so a face from the side gets the name of a clear one.
"""

# %% Imports
from itertools import combinations

import numpy as np
import pandas as pd

# %% Globals
BOX = ["x", "y", "width", "height"]
BLOCK = 1000
NEAREST = 50
BEST = 3


# %% Private helpers
def _overlap(one: np.ndarray, two: np.ndarray) -> np.ndarray:
    one, two = one[:, None], two[None]
    low = np.maximum(one[..., :2], two[..., :2])
    high = np.minimum(one[..., :2] + one[..., 2:], two[..., :2] + two[..., 2:])
    both = np.clip(high - low, 0, None).prod(-1)
    return both / np.maximum(
        one[..., 2:].prod(-1) + two[..., 2:].prod(-1) - both, 1e-12
    )


# %% Public functions
def same_place(
    faces: pd.DataFrame, known: pd.DataFrame, min_overlap: float
) -> pd.Series:
    """Return the person of the named face at the same place, the best overlap first."""
    person = pd.Series(None, index=faces.index, dtype=object)
    of_photo = known.groupby("id").groups
    for photo, rows in faces.groupby("id").groups.items():
        if photo not in of_photo:
            continue
        old = known.loc[of_photo[photo]]
        overlap = _overlap(faces.loc[rows, BOX].to_numpy(), old[BOX].to_numpy())
        while overlap.max() > min_overlap:
            row, column = np.unravel_index(overlap.argmax(), overlap.shape)
            person[rows[row]] = old["person"].iloc[column]
            overlap[row], overlap[:, column] = 0, 0
    return person


def tracks(
    faces: pd.DataFrame, vectors: np.ndarray, min_likeness: float, overlap_weight: float
) -> pd.Series:
    """Return the same number for the faces of one person in one moment."""
    track = pd.Series(range(len(faces)), index=faces.index)
    for rows in faces.groupby("moment").groups.values():
        photo, box = faces.loc[rows, "id"].to_numpy(), faces.loc[rows, BOX].to_numpy()
        likeness = vectors[rows] @ vectors[rows].T + overlap_weight * _overlap(box, box)
        pairs = [
            (likeness[a, b], a, b)
            for a, b in combinations(range(len(rows)), 2)
            if photo[a] != photo[b] and likeness[a, b] >= min_likeness
        ]
        members = {n: {n} for n in range(len(rows))}
        for _, a, b in sorted(pairs, reverse=True):
            one, two = members[a], members[b]
            if one is not two and not {photo[n] for n in one} & {photo[n] for n in two}:
                one |= two
                members |= dict.fromkeys(two, one)
        track[rows] = [rows[min(members[n])] for n in range(len(rows))]
    return track


def votes(
    faces: pd.DataFrame, vectors: np.ndarray, count: int
) -> tuple[list[str | None], list[float]]:
    """Return the person that the ``count`` most similar named faces name, and how sure.

    Each other moment has one vote.
    """
    track = pd.factorize(faces["track"])[0]
    size = track.max(initial=-1) + 1
    middle = np.zeros((size, vectors.shape[1]), np.float32)
    np.add.at(middle, track, vectors)
    middle /= np.maximum(np.linalg.norm(middle, axis=1, keepdims=True), 1e-12)
    known = np.flatnonzero(faces["person"].notna())
    person = faces["person"].to_numpy()[known]
    moment, group = pd.factorize(faces["moment"])[0], np.zeros(size, np.int64)
    group[track] = moment
    winner, sure = [None] * size, [0.0] * size
    for start in range(0, size if len(known) else 0, BLOCK):
        likeness = middle[start : start + BLOCK] @ vectors[known].T
        likeness[group[start : start + BLOCK, None] == moment[known][None]] = -1
        nearest = np.argsort(-likeness, axis=1)[:, :NEAREST]
        for n, (row, order) in enumerate(zip(likeness, nearest, strict=True), start):
            near = pd.Series(row[order], index=moment[known][order])
            first = (near > 0).to_numpy() & ~near.index.duplicated()
            voices = near.to_numpy()[first][:count]
            table = pd.Series(voices).groupby(person[order][first][:count])
            if len(voices) and table.size()[table.sum().idxmax()] > 1:
                winner[n] = table.sum().idxmax()
                sure[n] = float(table.get_group(winner[n]).nlargest(BEST).mean())
    return [winner[t] for t in track], [sure[t] for t in track]


def named(faces: pd.DataFrame, min_likeness: float) -> pd.DataFrame:
    """Set the person of each face and the source, one person once per photo."""
    names = faces.groupby("track")["person"]
    one, name = names.transform("nunique"), names.transform("first")
    source = pd.Series(None, index=faces.index, dtype=object)
    source[(one == 0) & (faces["sure"] >= min_likeness)] = "alike"
    source[one == 1] = "scene"
    source[faces["person"].notna()] = "known"
    person = faces["person"].where(source != "scene", name)
    person = person.where(source != "alike", faces["vote"])
    rank = source.map({"known": 0, "scene": 1, "alike": 2})
    order = faces.assign(person=person, rank=rank).dropna(subset=["person"])
    order = order.sort_values(["rank", "sure"], ascending=[True, False], kind="stable")
    twice = order.index[order.duplicated(["id", "person"]) & (order["rank"] > 0)]
    person[twice] = source[twice] = None
    return faces.assign(person=person, source=source)
