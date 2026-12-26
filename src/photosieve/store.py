# %% Description
"""Store: the features of the photos in one SQLite file.

One row holds one feature of one photo. Its ``key`` names what the value came
from, so a value with another key is out of date.
"""

# %% Imports
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

# %% Globals
TABLE = """CREATE TABLE IF NOT EXISTS feature (
    name TEXT NOT NULL, id NOT NULL, key TEXT NOT NULL, value NOT NULL,
    PRIMARY KEY (name, id)
)"""


# %% Private helpers
def _encode(value: object) -> object:
    if isinstance(value, np.ndarray):
        return value.astype("<f4").tobytes()
    return json.dumps(value) if isinstance(value, list) else value


def _decode(value: object) -> object:
    if isinstance(value, bytes):
        return np.frombuffer(value, "<f4")
    return json.loads(value) if isinstance(value, str) else value


def _values(con: sqlite3.Connection, name: str) -> dict:
    query = "SELECT id, key, value FROM feature WHERE name = ?"
    return {i: (key, value) for i, key, value in con.execute(query, (name,))}


# %% Public functions
def open_store(path: Path) -> sqlite3.Connection:
    """Open the file, or create it."""
    try:
        con = sqlite3.connect(path)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute(TABLE)
    except sqlite3.Error as err:
        raise OSError(f"cannot open the store {path}: {err}") from err
    return con


def current(con: sqlite3.Connection, name: str, keys: pd.Series) -> pd.Series:
    """Return the value of a feature for each photo id with the same key.

    ``keys`` holds the expected key per id. The result has no row for the other photos.
    """
    stored = _values(con, name)
    fresh = keys.index[[stored.get(i, ("",))[0] == key for i, key in keys.items()]]
    values = [_decode(stored[i][1]) for i in fresh]
    return pd.Series(values, index=fresh, name=name, dtype=object)


def write(con: sqlite3.Connection, rows: list[tuple]) -> None:
    """Store rows of feature name, photo id, key and value in one transaction."""
    encoded = [(name, i, key, _encode(value)) for name, i, key, value in rows]
    with con:
        con.executemany("INSERT OR REPLACE INTO feature VALUES (?, ?, ?, ?)", encoded)
