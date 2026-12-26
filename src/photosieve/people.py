# %% Description
"""People: who each face is, from the faces that already have a name.

A person keeps the name through the shots of a scene. A track holds the faces of
one person in one scene, so a face from the side gets the name of a clear one.
"""

# %% Imports
from itertools import combinations

import numpy as np
import pandas as pd

from photosieve.photos import read_faces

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


def _match(faces: pd.DataFrame, known: pd.DataFrame, min_overlap: float) -> pd.Series:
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


def _tracks(
    faces: pd.DataFrame, vectors: np.ndarray, min_likeness: float, overlap_weight: float
) -> pd.Series:
    track = pd.Series(range(len(faces)), index=faces.index)
    for rows in faces.dropna(subset=["scene"]).groupby("scene").groups.values():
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


def _votes(
    faces: pd.DataFrame, vectors: np.ndarray, votes: int
) -> tuple[list[str | None], list[float]]:
    track = pd.factorize(faces["track"])[0]
    size = track.max(initial=-1) + 1
    middle = np.zeros((size, vectors.shape[1]), np.float32)
    np.add.at(middle, track, vectors)
    middle /= np.maximum(np.linalg.norm(middle, axis=1, keepdims=True), 1e-12)
    moment = faces["scene"].where(faces["scene"].notna(), faces["id"]).astype(str)
    known = np.flatnonzero(faces["person"].notna())
    person = faces["person"].to_numpy()[known]
    moment, group = pd.factorize(moment)[0], np.zeros(size, np.int64)
    group[track] = moment
    winner, sure = [None] * size, [0.0] * size
    for start in range(0, size if len(known) else 0, BLOCK):
        likeness = middle[start : start + BLOCK] @ vectors[known].T
        likeness[group[start : start + BLOCK, None] == moment[known][None]] = -1
        nearest = np.argsort(-likeness, axis=1)[:, :NEAREST]
        for n, (row, order) in enumerate(zip(likeness, nearest, strict=True), start):
            near = pd.Series(row[order], index=moment[known][order])
            first = (near > 0).to_numpy() & ~near.index.duplicated()
            voices = near.to_numpy()[first][:votes]
            table = pd.Series(voices).groupby(person[order][first][:votes])
            if len(voices) and table.size()[table.sum().idxmax()] > 1:
                winner[n] = table.sum().idxmax()
                sure[n] = float(table.get_group(winner[n]).nlargest(BEST).mean())
    return [winner[t] for t in track], [sure[t] for t in track]


def _named(faces: pd.DataFrame, min_likeness: float) -> pd.DataFrame:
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


# %% Public functions
def people(
    table: pd.DataFrame,
    known: pd.DataFrame,
    match: dict[str, float],
    track: dict[str, float],
    name: dict[str, float],
) -> tuple[pd.DataFrame, np.ndarray]:
    """Return one row per face with its person, and the vectors of the faces.

    ``known`` holds ``id``, a position and ``person`` per named face. ``source`` says
    how a face got its person: ``known`` from that table, ``scene`` from the other
    shots, or ``alike`` from similar faces. ``vote`` is the person that the similar
    faces of other scenes name, with the similarity ``sure``. A track with two known
    persons gives no name to its other faces.
    """
    faces, vectors = read_faces(table["faces"])
    if len(faces) and np.isnan(vectors).all():
        raise ValueError("the faces have no vectors, set features.faces.identify")
    vectors = np.nan_to_num(vectors)
    faces["scene"] = faces["id"].map(table["scene"])
    faces["person"] = _match(faces, known, match["min_overlap"])
    faces["track"] = _tracks(faces, vectors, **track)
    faces["vote"], faces["sure"] = _votes(faces, vectors, name["votes"])
    return _named(faces, name["min_likeness"]).drop(columns="scene"), vectors
