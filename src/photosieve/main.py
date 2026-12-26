# %% Description
"""Main: extract features, rate photos, fit the taste and compare grades."""

# %% Imports
import base64
import sqlite3
import sys
import time
from collections.abc import Callable
from itertools import batched
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from photosieve.features import FEATURES
from photosieve.grades import GRADES
from photosieve.grades.taste import INPUTS, inputs, taste
from photosieve.grades.weighted import weighted
from photosieve.groups import GROUPS
from photosieve.names import named, same_place, tracks, votes
from photosieve.photos import COLUMNS, Photo, moments, read_faces
from photosieve.store import current, write

# %% Globals
BATCH = 32


# %% Private helpers
def _stored(
    photos: pd.DataFrame, con: sqlite3.Connection, name: str, config: dict
) -> tuple[pd.Series, pd.Series]:
    models = [
        Path(file).name for file in config["features"].get(name, {}).values() if file
    ]
    prefix = "|".join([str(FEATURES[name].VERSION), *models])
    keys = pd.Series(prefix, index=photos.index, dtype=object)
    for column in FEATURES[name].INPUTS:
        keys = keys + "|" + photos[column]
    return keys, current(con, name, keys)


def _value(name: str, extract_one: Callable[[Photo], object], photo: Photo) -> object:
    try:
        return extract_one(photo)
    except Exception as err:  # noqa: BLE001
        print(f"photosieve: no {name} for {photo.path}: {err!r}", file=sys.stderr)
        return None


def _top_share(grade: pd.Series, liked: pd.Series) -> float:
    top = grade == grade.max()
    return float(liked[top].mean())


def _rows(table: pd.DataFrame) -> pd.DataFrame:
    beside = table["scene"].isin(table.loc[table["liked"], "scene"].dropna())
    return table[table["liked"] | ~beside]


def _model(table: pd.DataFrame, alpha: float) -> dict[str, list[float]]:
    rows = _rows(table)
    scaler = StandardScaler()
    ranker = LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=2000)
    ranker.fit(scaler.fit_transform(inputs(rows)), rows["liked"])
    return {
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "weights": ranker.coef_[0].tolist(),
    }


def _recall(grade: pd.Series, table: pd.DataFrame) -> float:
    mixed = table.assign(grade=grade).sample(frac=1, random_state=0)
    one = mixed.sort_values("grade", ascending=False, kind="stable")
    shown = one[one["scene"].isna() | ~one["scene"].duplicated()]
    count = int(table["liked"].sum())
    return float(shown["liked"].head(2 * count).sum() / count)


# %% Public functions
def extract(
    photos: pd.DataFrame, con: sqlite3.Connection, names: list[str], config: dict
) -> int:
    """Compute the missing features of the photos, the newest photos first.

    A photo that a feature cannot read does not stop the others. Each batch is
    stored at once, so a stop loses at most one batch. Return the number of values
    that are still missing.
    """
    readable = photos[photos["path"] != ""].sort_values("day", ascending=False)
    keys, missing, compute = {}, pd.DataFrame(index=readable.index), {}
    for name in names:
        keys[name], values = _stored(readable, con, name, config)
        missing[name] = ~readable.index.isin(values.index)
        if missing[name].any():
            compute[name] = FEATURES[name].load(**config["features"].get(name, {}))
    waiting = readable.loc[missing.any(axis=1), list(Photo._fields[1:])]
    print(f"extract: {len(photos)} photos, {len(waiting)} to do", flush=True)
    start, done, failed = time.monotonic(), 0, 0
    for batch in batched(map(Photo._make, waiting.itertuples()), BATCH):
        rows = [
            (name, photo.id, keys[name][photo.id], _value(name, compute[name], photo))
            for photo in batch
            for name in names
            if missing.at[photo.id, name]
        ]
        write(con, [row for row in rows if row[3] is not None])
        failed += sum(row[3] is None for row in rows)
        done += len(batch)
        speed = done / (time.monotonic() - start)
        print(f"extract: {done} of {len(waiting)}, {speed:.1f}/s", flush=True)
    return failed


def rate(
    photos: pd.DataFrame, con: sqlite3.Connection, config: dict, model: dict | None
) -> pd.DataFrame:
    """Return the photos with their features, groups and grades."""
    table = photos[COLUMNS].copy()
    for name in FEATURES:
        table[name] = _stored(photos, con, name, config)[1].reindex(table.index)
    if table[list(FEATURES)].isna().all(axis=None):
        raise ValueError("the store has no feature of these photos, run extract first")
    for name, group in GROUPS.items():
        table = table.join(group(table, **config["groups"].get(name, {})))
    for name, grade in GRADES.items():
        table[name] = grade(table, **config["grades"].get(name, {}))
    table["taste"] = taste(table, model) if model else np.nan
    for name, options in config["weighted"].items():
        table[name] = weighted(table, **options)
    return table


def compare(table: pd.DataFrame, grades: list[str]) -> pd.DataFrame:
    """Count how often each grade puts a liked photo on top of its scene.

    Only scenes with liked and other photos count, and only when all photos have
    the grade and it differs. ``wins`` counts a tie by its share. ``chance`` is what
    a random order wins.
    """
    rows = []
    scenes = [s for _, s in table.groupby("scene") if 0 < s["liked"].sum() < len(s)]
    for name in grades:
        used = [s for s in scenes if s[name].notna().all() and s[name].nunique() > 1]
        wins = sum(_top_share(s[name], s["liked"]) for s in used)
        chance = sum(s["liked"].mean() for s in used)
        rows.append((name, len(scenes), len(used), round(wins, 1), round(chance, 1)))
    return pd.DataFrame(rows, columns=["grade", "scenes", "used", "wins", "chance"])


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
    faces["moment"] = faces["id"].map(moments(table))
    faces["person"] = same_place(faces, known, **match)
    faces["track"] = tracks(faces, vectors, **track)
    faces["vote"], faces["sure"] = votes(faces, vectors, name["votes"])
    return named(faces, name["min_likeness"]).drop(columns="moment"), vectors


def fit(
    table: pd.DataFrame,
    min_liked: int,
    min_years: int,
    min_gain: float,
    alpha: float,
) -> tuple[dict | None, pd.DataFrame]:
    """Fit the taste model, and test it on years that it did not learn from.

    Each year with ``min_liked`` liked photos is the test year once. The test
    counts the liked photos among the best ones, twice as many as there are liked
    photos. The model is None when it does not find ``min_gain`` more of them than
    ``quality`` does, or when fewer than ``min_years`` such years exist. A larger
    ``alpha`` keeps the model simpler.
    """
    known = table.dropna(subset=[*INPUTS, "day"])
    known = known.assign(year=known["day"].dt.year)
    liked = known.groupby("year")["liked"].sum()
    known = known[known["year"].isin(liked.index[liked >= min_liked])]
    rows = []
    if known["year"].nunique() >= min_years:
        for year, test in known.groupby("year"):
            grade = taste(test, _model(known.drop(test.index), alpha))
            rows.append((year, _recall(grade, test), _recall(test["quality"], test)))
    report = pd.DataFrame(rows, columns=["year", "taste", "quality"]).round(3)
    gain = (report["taste"] - report["quality"]).mean()
    return (_model(known, alpha) if gain >= min_gain else None), report


def save(text: str, path: Path) -> None:
    """Write a file that appears under its name only when it is complete."""
    part = path.with_name(path.name + ".part")
    part.write_text(text)
    part.replace(path)


def to_tsv(table: pd.DataFrame) -> str:
    """Return the version, the day, the groups and the grades of each photo as text."""
    hidden = ({*COLUMNS, *FEATURES} - {*GRADES, "version", "day"}) & set(table)
    return table.drop(columns=hidden).to_csv(sep="\t", float_format="%.1f")


def faces_to_tsv(faces: pd.DataFrame, vectors: np.ndarray) -> str:
    """Return one line per face.

    ``vector`` is base64 of little-endian floats, and empty when the face has none.
    """
    raw = vectors.astype("<f4")
    text = [base64.b64encode(v.tobytes()).decode() if v.any() else "" for v in raw]
    return faces.assign(vector=text).to_csv(sep="\t", index=False, float_format="%.4f")
