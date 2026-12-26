# %% Description
"""Main: extract the features of photos, and rate the photos with them."""

# %% Imports
import sqlite3
import time
from collections.abc import Callable
from itertools import batched
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import yaml

from photosieve.features import FEATURES
from photosieve.grades import GRADES
from photosieve.grades.taste import taste
from photosieve.grades.weighted import weighted
from photosieve.groups import GROUPS
from photosieve.photos import Photo
from photosieve.store import current, write

# %% Globals
CONFIG = Path(__file__).with_name("config.yaml")
INPUTS = ["path", "version", "taken", "day", "lat", "lon", "width", "height"]
BATCH = 32


# %% Private helpers
def _keys(photos: pd.DataFrame, feature: ModuleType) -> pd.Series:
    parts = [photos[name] for name in feature.INPUTS]
    return pd.Series(
        ["|".join([str(feature.VERSION), *row]) for row in zip(*parts, strict=True)],
        index=photos.index,
        dtype=object,
    )


def _value(name: str, extract_one: Callable[[Photo], object], photo: Photo) -> object:
    try:
        return extract_one(photo)
    except (OSError, ValueError, SyntaxError) as err:
        print(f"photosieve: no {name} for {photo.path}: {err}", flush=True)
        return None


# %% Public functions
def read_config(path: Path | None) -> dict:
    """Return the config of the package, with the entries of a file on top.

    An entry of the file replaces the whole entry of the same name.
    """
    config = yaml.safe_load(CONFIG.read_text())
    own = yaml.safe_load(path.read_text()) if path else {}
    if unknown := set(own or {}) - set(config):
        raise ValueError(f"{path}: unknown sections {sorted(unknown)}")
    return {
        name: {**part, **((own or {}).get(name) or {})} for name, part in config.items()
    }


def extract(
    photos: pd.DataFrame, con: sqlite3.Connection, names: list[str], config: dict
) -> int:
    """Compute the missing features of the photos, the newest photos first.

    Each batch is stored at once, so a stop loses at most one batch. Return the
    number of values that could not be computed.
    """
    readable = photos[photos["path"] != ""].sort_values("day", ascending=False)
    keys = {name: _keys(readable, FEATURES[name]) for name in names}
    have = {name: current(con, name, key).index for name, key in keys.items()}
    todo = {name: set(readable.index.difference(have[name])) for name in names}
    extractors = {
        name: FEATURES[name].load(**config["features"].get(name, {}))
        for name in names
        if todo[name]
    }
    waiting = [i for i in readable.index if any(i in todo[name] for name in names)]
    print(f"extract: {len(photos)} photos, {len(waiting)} to do", flush=True)
    start, failed = time.monotonic(), 0
    for number, batch in enumerate(batched(waiting, BATCH), 1):
        rows = []
        for i in batch:
            photo = Photo(i, *readable.loc[i, list(Photo._fields[1:])])
            rows += [
                (name, i, keys[name][i], _value(name, extractors[name], photo))
                for name in names
                if i in todo[name]
            ]
        write(con, rows)
        failed += sum(row[3] is None for row in rows)
        done = min(number * BATCH, len(waiting))
        speed = done / (time.monotonic() - start)
        print(f"extract: {done} of {len(waiting)}, {speed:.1f}/s", flush=True)
    return failed


def rate(
    photos: pd.DataFrame, con: sqlite3.Connection, config: dict, model: dict | None
) -> pd.DataFrame:
    """Return the photos with their features, groups and grades."""
    table = photos.drop(columns="faces")
    for name, feature in FEATURES.items():
        table[name] = current(con, name, _keys(photos, feature)).reindex(table.index)
    for name, group in GROUPS.items():
        table = table.join(group(table, **config["groups"][name]))
    measured = {
        name: grade(table, **config["grades"].get(name, {}))
        for name, grade in GRADES.items()
    }
    table = table.assign(**measured, taste=np.nan)
    if model:
        table["taste"] = taste(table, model)
    for name, spec in config["weighted"].items():
        table[name] = weighted(table, **spec)
    return table


def save(table: pd.DataFrame, path: Path) -> None:
    """Write the version, the groups and the grades of each photo to a file.

    The file appears under its name only when it is complete.
    """
    hidden = [*INPUTS[2:], "path", "own", "liked", "embedding", "dhash", "faces"]
    part = path.with_name(path.name + ".part")
    table.drop(columns=hidden).to_csv(part, sep="\t", float_format="%.1f")
    part.replace(path)
