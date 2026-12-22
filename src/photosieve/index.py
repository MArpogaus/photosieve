# %% Description
"""The index: the features of each photo in one SQLite file.

``index.sqlite`` in the state directory, or in ``PHOTOSIEVE_INDEX_DIR``,
holds one row per photo, keyed by fileid: etag, preview path, model hash,
features version, embedding and quality features. A row is current when
its etag, preview path, model hash and features version match the photo. A
current row without an embedding marks a preview that the index could not
read. The target ``index`` tries such a photo again in each run.
"""

# %% Imports
import os
import sqlite3
import sys
import zipfile
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from photosieve.data import YearData, read_list
from photosieve.features import (
    BATCH_SIZE,
    QUALITY_COLUMNS,
    Embedder,
    check_unreadable,
    compute,
    progress_printer,
)

# %% Globals
FILE = "index.sqlite"
KEYS = ["fileid", "etag", "preview"]
QUALITY = ["dhash", *QUALITY_COLUMNS]
ABSENT, UNREADABLE, READY = 0, 1, 2
CHUNK = 500
BAD_FILE = (OSError, EOFError, KeyError, ValueError, zipfile.BadZipFile)
COLUMNS = (
    "fileid INTEGER PRIMARY KEY",
    "etag TEXT NOT NULL",
    "preview TEXT NOT NULL",
    "model_sha256 TEXT NOT NULL",
    "features_version INTEGER NOT NULL",
    "embedding BLOB",
    "dhash INTEGER",
    *(f"{c} REAL" for c in QUALITY_COLUMNS),
)


# %% Classes
@dataclass(frozen=True)
class Model:
    """The version of the features: a row of another version is not current.

    Attributes
    ----------
    sha256 : str
        SHA-256 of the embedder weights.
    version : int
        ``features_version``, the manual switch for a change of the feature code.
    """

    sha256: str
    version: int

    @classmethod
    def of(cls, features: dict) -> "Model":
        """Read the version from ``params/features.yaml``.

        Parameters
        ----------
        features : dict
            The ``features`` block with ``model_sha256`` and ``features_version``.

        Returns
        -------
        Model
            The version of the features.
        """
        return cls(str(features["model_sha256"]), int(features["features_version"]))


# %% Private helpers
def _select(con: sqlite3.Connection, columns: str, fileids) -> list[tuple]:
    ids = [int(i) for i in fileids]
    rows: list[tuple] = []
    for start in range(0, len(ids), CHUNK):
        part = ids[start : start + CHUNK]
        marks = ",".join("?" * len(part))
        query = f"SELECT {columns} FROM photo WHERE fileid IN ({marks})"
        rows += con.execute(query, part).fetchall()
    return rows


def _features(con: sqlite3.Connection, fileids) -> tuple[pd.DataFrame, np.ndarray]:
    columns = ", ".join(["fileid", "embedding", *QUALITY])
    rows = [r for r in _select(con, columns, fileids) if r[1] is not None]
    rows.sort(key=lambda r: r[0])
    table = pd.DataFrame([(r[0], *r[2:]) for r in rows], columns=["fileid", *QUALITY])
    table = table.astype({"fileid": "int64", "dhash": "int64"})
    table["dhash"] = table["dhash"].to_numpy().view(np.uint64)
    if not rows:
        return table, np.zeros((0, 0), np.float32)
    return table, np.stack([np.frombuffer(r[1], "<f4") for r in rows])


def _width(con: sqlite3.Connection, model: Model) -> int:
    row = con.execute(
        "SELECT length(embedding) FROM photo WHERE embedding IS NOT NULL "
        "AND model_sha256 = ? AND features_version = ? LIMIT 1",
        (model.sha256, model.version),
    ).fetchone()
    return 0 if row is None else row[0] // 4


def _absent(files: pd.DataFrame, have: np.ndarray) -> int:
    return int(((have == ABSENT) & (files["preview"] != "")).to_numpy().sum())


def _read_npz(path: Path, model: Model) -> tuple[pd.DataFrame, np.ndarray]:
    with np.load(path) as npz:
        if Model(str(npz["model_sha256"]), int(npz["features_version"])) != model:
            raise ValueError("other model hash or features version")
        keys, emb = pd.DataFrame({k: npz[k] for k in KEYS}), npz["emb"]
    if len(keys) != len(emb):
        raise ValueError(f"{len(keys)} keys but {len(emb)} embeddings")
    return keys.astype({"fileid": "int64", "etag": str, "preview": str}), emb


def _read_feather(path: Path, model: Model) -> pd.DataFrame:
    table = pd.read_feather(path)
    missing = [c for c in [*KEYS, *QUALITY, "features_version"] if c not in table]
    if missing:
        raise ValueError(f"lacks the columns {missing}")
    if not (table["features_version"] == model.version).all():
        raise ValueError("other features version")
    return table.astype({"fileid": "int64", "etag": str, "preview": str})


# %% Public functions
def connect(state: Path, write: bool = False) -> sqlite3.Connection:
    """Open the index of a state directory.

    The environment variable ``PHOTOSIEVE_INDEX_DIR`` names another
    directory for the index, so that the states of several users share one.

    Parameters
    ----------
    state : Path
        State directory.
    write : bool, optional
        Open for writing: create the file and the table when they are
        missing, in WAL mode. By default the index opens read-only, and a
        missing file reads as an empty index.

    Returns
    -------
    sqlite3.Connection
        The connection; close it after use.
    """
    path = Path(os.environ.get("PHOTOSIEVE_INDEX_DIR") or state) / FILE
    if write:
        con = sqlite3.connect(path)
        con.execute("PRAGMA journal_mode=WAL")
    elif path.exists():
        return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    else:
        con = sqlite3.connect(":memory:")
    con.execute(f"CREATE TABLE IF NOT EXISTS photo ({', '.join(COLUMNS)})")
    con.commit()
    return con


def status(con: sqlite3.Connection, files: pd.DataFrame, model: Model) -> np.ndarray:
    """Return the state of the index row of each photo.

    Parameters
    ----------
    con : sqlite3.Connection
        From :func:`connect`.
    files : pd.DataFrame
        ``fileid``, ``etag`` and ``preview`` of the photos.
    model : Model
        The current version of the features.

    Returns
    -------
    np.ndarray
        Per row of ``files``: ``READY`` for a current row with features,
        ``UNREADABLE`` for a current row without, else ``ABSENT``.
    """
    names = ", ".join([*KEYS, "model_sha256", "features_version"])
    rows = pd.DataFrame(
        _select(con, f"{names}, embedding IS NOT NULL", files["fileid"]),
        columns=[*KEYS, "sha256", "version", "ready"],
    ).astype({"fileid": "int64", "etag": str, "preview": str})
    rows = rows[(rows["sha256"] == model.sha256) & (rows["version"] == model.version)]
    found = files[KEYS].merge(rows[[*KEYS, "ready"]], on=KEYS, how="left")["ready"]
    return np.where(found.isna(), ABSENT, np.where(found == 1, READY, UNREADABLE))


def store(
    con: sqlite3.Connection,
    files: pd.DataFrame,
    model: Model,
    table: pd.DataFrame,
    emb: np.ndarray,
) -> None:
    """Write the rows of a batch of photos in one transaction.

    Parameters
    ----------
    con : sqlite3.Connection
        From :func:`connect` with ``write``.
    files : pd.DataFrame
        ``fileid``, ``etag`` and ``preview`` of the photos of the batch.
    model : Model
        The version of the features.
    table : pd.DataFrame
        ``fileid``, ``dhash`` and the ``QUALITY_COLUMNS`` of the photos with
        features. A photo of ``files`` without a row here gets a row without
        features.
    emb : np.ndarray
        Embeddings in the row order of ``table``.
    """
    row_of = {int(f): i for i, f in enumerate(table["fileid"])}
    dhash = table["dhash"].to_numpy(np.uint64).view(np.int64)
    values = table[list(QUALITY_COLUMNS)].to_numpy(np.float64)
    blank = (None,) * len(QUALITY)
    rows = []
    for fileid, etag, preview in files[KEYS].itertuples(index=False):
        i = row_of.get(int(fileid))
        found = (
            (None, *blank)
            if i is None
            else (emb[i].astype("<f4").tobytes(), int(dhash[i]), *values[i].tolist())
        )
        rows.append((int(fileid), etag, preview, model.sha256, model.version, *found))
    marks = ",".join("?" * len(COLUMNS))
    with con:
        con.executemany(f"INSERT OR REPLACE INTO photo VALUES ({marks})", rows)


def update(
    con: sqlite3.Connection,
    files: pd.DataFrame,
    root: Path,
    model: Model,
    get_embedder: Callable[[], Embedder],
    stop: Callable[[], bool],
) -> int:
    """Index the photos that have no current row with features.

    The photos go in batches of ``BATCH_SIZE``, in the order of ``files``.
    Each batch is one transaction. ``stop`` is asked before each batch, so a
    stop keeps every batch that has started.

    Parameters
    ----------
    con : sqlite3.Connection
        From :func:`connect` with ``write``.
    files : pd.DataFrame
        ``fileid``, ``etag`` and ``preview`` of the photos to index.
    root : Path
        Preview root.
    model : Model
        The version of the features.
    get_embedder : Callable[[], Embedder]
        Builds the embedder; called only when a photo needs features.
    stop : Callable[[], bool]
        True ends the run before the next batch.

    Returns
    -------
    int
        Photos left when ``stop`` ended the run, else 0.

    Raises
    ------
    RuntimeError
        If more than half of the photos that the index tried, in this run or
        before, have no features (see
        :func:`photosieve.features.check_unreadable`).
    """
    have = status(con, files, model)
    todo = files[(have != READY) & (files["preview"] != "").to_numpy()]
    print(
        f"index: {len(files)} photos, {int((have == READY).sum())} indexed, "
        f"{len(todo)} to index",
        flush=True,
    )
    left = 0
    if len(todo):
        embedder = get_embedder()
        report = progress_printer("index")
        for done in range(0, len(todo), BATCH_SIZE):
            if stop():
                left = len(todo) - done
                break
            batch = todo.iloc[done : done + BATCH_SIZE]
            store(con, batch, model, *compute(batch, root, embedder))
            report(done + len(batch), len(todo))
    have = status(con, files, model)
    check_unreadable(int((have != ABSENT).sum()), int((have == READY).sum()))
    return left


def unindexed(state: Path, year: int, model: Model) -> int:
    """Count the photos of a split year with a preview but no current row.

    Parameters
    ----------
    state : Path
        State directory with ``split/<year>.list.tsv`` and the index.
    year : int
        Calendar year.
    model : Model
        The current version of the features.

    Returns
    -------
    int
        Photos that the target ``index`` has not indexed yet.
    """
    files = read_list(state / "split" / f"{year}.list.tsv")
    with closing(connect(state)) as con:
        return _absent(files, status(con, files, model))


def load_year(state: Path, year: int, model: Model, partial: bool = False) -> YearData:
    """Join the split files of one year with its index rows.

    Parameters
    ----------
    state : Path
        State directory with ``split/`` and the index.
    year : int
        Calendar year.
    model : Model
        The current version of the features.
    partial : bool
        When true, a photo with a preview but no current row joins
        ``missing`` instead of stopping the load.

    Returns
    -------
    YearData
        The photos that have features. ``missing`` holds the photos without a
        preview and those whose preview the index could not read. A year
        without features keeps the embedding width of the index.

    Raises
    ------
    ValueError
        If a photo with a preview has no current row and ``partial`` is false.
    """
    split = state / "split"
    files = read_list(split / f"{year}.list.tsv")
    with closing(connect(state)) as con:
        have = status(con, files, model)
        absent = _absent(files, have)
        if absent and not partial:
            raise ValueError(f"{absent} photos of {year} have no index row")
        table, emb = _features(con, files.loc[have == READY, "fileid"])
        if not len(emb):
            emb = np.zeros((0, _width(con, model)), np.float32)
    meta = pd.read_feather(split / f"{year}.meta.feather")
    labels = pd.read_csv(split / f"{year}.labels.tsv", sep="\t")
    df = meta.merge(labels, on="fileid", validate="1:1")
    df = df.merge(table.assign(_row=np.arange(len(table))), on="fileid", validate="1:1")
    df = df.sort_values(["epoch", "fileid"], kind="stable").reset_index(drop=True)
    missing = np.setdiff1d(meta["fileid"].to_numpy(), df["fileid"].to_numpy())
    favorites = labels.loc[labels["favorite"].astype(bool), "fileid"].to_numpy()
    return YearData(
        year=year,
        meta=df.drop(columns=["favorite", "_row"]),
        emb=emb[df["_row"].to_numpy()].astype(np.float32),
        favorite=df["favorite"].to_numpy().astype(bool),
        missing=missing,
        missing_favorites=np.intersect1d(missing, favorites),
    )


def import_npz(
    con: sqlite3.Connection, state: Path, manifest: pd.DataFrame, model: Model
) -> int:
    """Move the rows of the old per-year cache files into the index.

    The files are ``embed/<year>.npz`` and ``quality/<year>.feather``. A row
    moves when both files hold it, the manifest lists its fileid, etag and
    preview path, and the index holds no current row with features for it.
    A pair of files with another model hash or features version, or that
    cannot be read, is skipped with a line on stderr. The files stay.

    Parameters
    ----------
    con : sqlite3.Connection
        From :func:`connect` with ``write``.
    state : Path
        State directory with ``embed/`` and ``quality/``.
    manifest : pd.DataFrame
        Output of :func:`photosieve.data.read_manifest`.
    model : Model
        The current version of the features.

    Returns
    -------
    int
        Rows written.
    """
    total = 0
    for path in sorted((state / "embed").glob("*.npz")):
        try:
            keys, emb = _read_npz(path, model)
            table = _read_feather(state / "quality" / f"{path.stem}.feather", model)
        except BAD_FILE as err:
            print(f"photosieve: skip {path.stem}: {err!r}", file=sys.stderr)
            continue
        rows = keys.assign(_row=np.arange(len(keys)))
        rows = rows.merge(table, on=KEYS).merge(manifest[KEYS], on=KEYS)
        rows = rows.drop_duplicates("fileid").reset_index(drop=True)
        rows = rows[status(con, rows, model) != READY].reset_index(drop=True)
        store(con, rows, model, rows, emb[rows["_row"].to_numpy()])
        print(f"import-npz {path.stem}: {len(rows)} of {len(keys)} rows")
        total += len(rows)
    return total
