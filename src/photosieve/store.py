# %% Description
"""Store: the features of the photos in one SQLite file.

One row holds one feature of one photo. Its ``key`` names what the value came
from, so a value with another key is out of date. A missing value marks a photo
that the feature could not read; the next run tries it again.
"""

# %% Imports
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

# %% Globals
TABLE = """CREATE TABLE IF NOT EXISTS feature (
    name TEXT NOT NULL, id NOT NULL, key TEXT NOT NULL, value,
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
    query = "SELECT id, key, value FROM feature WHERE name = ? AND value IS NOT NULL"
    return {i: (key, value) for i, key, value in con.execute(query, (name,))}


# %% Public functions
def open_store(path: Path) -> sqlite3.Connection:
    """Open the file, or create it."""
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute(TABLE)
    return con


def current(con: sqlite3.Connection, name: str, keys: pd.Series) -> pd.Series:
    """Return the value of a feature for each photo id with the same key.

    ``keys`` holds the expected key per id. The other photos are left out.
    """
    stored = _values(con, name)
    fresh = {
        i: _decode(stored[i][1])
        for i, key in keys.items()
        if i in stored and stored[i][0] == key
    }
    return pd.Series(fresh, name=name, dtype=object).reindex(
        pd.Index(list(fresh), dtype=keys.index.dtype)
    )


def write(con: sqlite3.Connection, rows: list[tuple]) -> None:
    """Store rows of feature name, photo id, key and value in one transaction."""
    encoded = [(name, i, key, _encode(value)) for name, i, key, value in rows]
    with con:
        con.executemany("INSERT OR REPLACE INTO feature VALUES (?, ?, ?, ?)", encoded)
