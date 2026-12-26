# %% Description
"""Main: extract the features of photos, and rate the photos with them."""

# %% Imports
import sqlite3
import sys
import time
from collections.abc import Callable
from itertools import batched
from pathlib import Path

import numpy as np
import pandas as pd

from photosieve.features import FEATURES
from photosieve.grades import GRADES
from photosieve.grades.taste import taste
from photosieve.grades.weighted import weighted
from photosieve.groups import GROUPS
from photosieve.photos import COLUMNS, Photo
from photosieve.store import current, write

# %% Globals
BATCH = 32


# %% Private helpers
def _stored(
    photos: pd.DataFrame, con: sqlite3.Connection, name: str, config: dict
) -> tuple[pd.Series, pd.Series]:
    models = [Path(file).name for file in config["features"].get(name, {}).values()]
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
        table = table.join(group(table, **config["groups"][name]))
    for name, grade in GRADES.items():
        table[name] = grade(table, **config["grades"].get(name, {}))
    table["taste"] = taste(table, model) if model else np.nan
    for name, options in config["weighted"].items():
        table[name] = weighted(table, **options)
    return table


def save(text: str, path: Path) -> None:
    """Write a file that appears under its name only when it is complete."""
    part = path.with_name(path.name + ".part")
    part.write_text(text)
    part.replace(path)


def to_tsv(table: pd.DataFrame) -> str:
    """Return the version, the groups and the grades of each photo as text."""
    hidden = ({*COLUMNS, *FEATURES} - {*GRADES, "version"}) & set(table)
    return table.drop(columns=hidden).to_csv(sep="\t", float_format="%.1f")
