# %% Description
"""Manifest, per-year split, preview loading and the data of a ranked year.

The manifest is the TSV that the adapter's export query (rueckschau)
writes: one row per photo of one Nextcloud user, without a header,
``ORDER BY fileid``.
"""

# %% Imports
import csv
import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# %% Globals
MANIFEST_COLUMNS = (
    "fileid",
    "etag",
    "year",
    "datetaken",
    "epoch",
    "w",
    "h",
    "lat",
    "lon",
    "favorite",
    "preview",
    "faces",
    "face_max_area",
    "place",
    "own",
    "feed_favorite",
    "country",
    "people",
)
META_COLUMNS = (
    "fileid",
    "etag",
    "epoch",
    "datetaken",
    "w",
    "h",
    "lat",
    "lon",
    "faces",
    "face_max_area",
    "place",
    "own",
    "country",
    "people",
)
PREVIEW_RE = re.compile(r"^(?:[0-9a-f]/){7}([0-9]+)/[0-9]+-[0-9]+\.(?:jpg|png|webp)$")
_BOOL = {"t": True, "f": False}


# %% Private helpers
def _check_previews(fileid: pd.Series, preview: pd.Series) -> None:
    for fid, rel in zip(fileid, preview, strict=True):
        if not rel:
            continue
        match = PREVIEW_RE.match(rel)
        digest = hashlib.md5(str(fid).encode()).hexdigest()[:7]
        if match is None or int(match.group(1)) != fid or rel[:13:2] != digest:
            raise ValueError(f"bad preview path for fileid {fid}: {rel!r}")


def _number(column: pd.Series, dtype: str) -> pd.Series:
    values = pd.to_numeric(column.replace("", np.nan), errors="raise")
    return values.astype(dtype)


# %% Public functions
def read_manifest(path: Path) -> pd.DataFrame:
    """Read and validate the manifest TSV.

    Parameters
    ----------
    path : Path
        TSV written by the adapter's export query (rueckschau).

    Returns
    -------
    pd.DataFrame
        One row per photo with the columns of ``MANIFEST_COLUMNS``. An
        empty file gives no row: the user has no photos.

    Raises
    ------
    ValueError
        If a row has the wrong number of fields, a field cannot be parsed,
        a fileid repeats or a preview path does not belong to its fileid.
    """
    try:
        raw = pd.read_csv(
            path,
            sep="\t",
            header=None,
            dtype=str,
            keep_default_na=False,
            quoting=csv.QUOTE_NONE,
        )
    except pd.errors.EmptyDataError:
        raw = pd.DataFrame(columns=range(len(MANIFEST_COLUMNS)), dtype=str)
    if raw.shape[1] != len(MANIFEST_COLUMNS):
        raise ValueError(
            f"manifest has {raw.shape[1]} columns, expected {len(MANIFEST_COLUMNS)}"
        )
    raw.columns = list(MANIFEST_COLUMNS)
    for flag in ("favorite", "own", "feed_favorite"):
        bad = ~raw[flag].isin(list(_BOOL))
        if bad.any():
            raise ValueError(f"bad {flag} value in {int(bad.sum())} rows")
    df = pd.DataFrame(
        {
            "fileid": _number(raw["fileid"], "int64"),
            "etag": raw["etag"],
            "year": _number(raw["year"], "int64"),
            "datetaken": pd.to_datetime(raw["datetaken"], format="ISO8601"),
            "epoch": _number(raw["epoch"], "int64"),
            "w": _number(raw["w"], "int64"),
            "h": _number(raw["h"], "int64"),
            "lat": _number(raw["lat"], "float64"),
            "lon": _number(raw["lon"], "float64"),
            "favorite": raw["favorite"].map(_BOOL).astype(bool),
            "preview": raw["preview"],
            "faces": _number(raw["faces"], "int64"),
            "face_max_area": _number(raw["face_max_area"], "float64"),
            "place": raw["place"],
            "own": raw["own"].map(_BOOL).astype(bool),
            "feed_favorite": raw["feed_favorite"].map(_BOOL).astype(bool),
            "country": raw["country"],
            "people": raw["people"],
        }
    )
    if df["fileid"].duplicated().any():
        raise ValueError("manifest repeats a fileid")
    _check_previews(df["fileid"], df["preview"])
    return df


def year_rows(
    manifest: pd.DataFrame, year: int, window: tuple[str, str] | None = None
) -> pd.DataFrame:
    """Return the rows of one year, limited to the days of a window.

    Parameters
    ----------
    manifest : pd.DataFrame
        Output of :func:`read_manifest`.
    year : int
        Calendar year of ``datetaken``.
    window : tuple[str, str] | None
        First and last day (``YYYY-MM-DD``, both included) to keep.
        ``None`` keeps the whole year.

    Returns
    -------
    pd.DataFrame
        The selected rows of ``manifest``.
    """
    sub = manifest[manifest["year"] == year]
    if window is None:
        return sub
    day = sub["datetaken"].dt.strftime("%Y-%m-%d")
    return sub[(day >= window[0]) & (day <= window[1])]


def split_year(
    manifest: pd.DataFrame,
    year: int,
    outdir: Path,
    window: tuple[str, str] | None = None,
) -> int:
    """Write the list, meta and label files of one year.

    The files are sorted by fileid, so the same photos give the same bytes
    whatever the row order of the manifest.

    Parameters
    ----------
    manifest : pd.DataFrame
        Output of :func:`read_manifest`.
    year : int
        Calendar year of ``datetaken``.
    outdir : Path
        Directory for ``<year>.list.tsv``, ``<year>.meta.feather`` and
        ``<year>.labels.tsv``.
    window : tuple[str, str] | None
        First and last day (``YYYY-MM-DD``, both included) of the photos to
        keep, for example one trip. ``None`` keeps the whole year.

    Returns
    -------
    int
        Number of photos of the year.
    """
    sub = year_rows(manifest, year, window).sort_values("fileid")
    sub = sub.reset_index(drop=True)
    outdir.mkdir(parents=True, exist_ok=True)
    sub[["fileid", "etag", "preview"]].to_csv(
        outdir / f"{year}.list.tsv", sep="\t", index=False
    )
    sub[list(META_COLUMNS)].to_feather(outdir / f"{year}.meta.feather")
    labels = sub[["fileid"]].assign(
        favorite=sub["favorite"].astype(int),
        feed_favorite=sub["feed_favorite"].astype(int),
    )
    labels.to_csv(outdir / f"{year}.labels.tsv", sep="\t", index=False)
    return len(sub)


def read_list(path: Path) -> pd.DataFrame:
    """Read a ``<year>.list.tsv`` file.

    Parameters
    ----------
    path : Path
        File written by :func:`split_year`.

    Returns
    -------
    pd.DataFrame
        Columns ``fileid``, ``etag`` and ``preview`` (empty when missing).
    """
    return pd.read_csv(
        path,
        sep="\t",
        dtype={"fileid": "int64", "etag": str, "preview": str},
        keep_default_na=False,
        quoting=csv.QUOTE_NONE,
    )


def load_preview(root: Path, rel: str, size: int) -> Image.Image:
    """Open a preview and decode it at about ``size`` pixels.

    Parameters
    ----------
    root : Path
        Preview root, ``<datadir>/appdata_<instanceid>/preview``.
    rel : str
        Path relative to ``root``, checked against ``PREVIEW_RE``.
    size : int
        Smallest long side wanted. JPEG decoding skips to the smallest
        scale at or above it.

    Returns
    -------
    Image.Image
        RGB image.

    Raises
    ------
    ValueError
        If ``rel`` is not a preview path.
    """
    if not PREVIEW_RE.match(rel):
        raise ValueError(f"not a preview path: {rel!r}")
    with Image.open(root / rel) as img:
        img.draft("RGB", (size, size))
        return img.convert("RGB")


@dataclass
class YearData:
    """Features, metadata and labels of the ranked photos of one year.

    Rows are sorted by ``epoch`` and then by ``fileid``.

    Attributes
    ----------
    year : int
        Calendar year.
    meta : pd.DataFrame
        ``META_COLUMNS`` plus the quality columns.
    emb : np.ndarray
        Image embeddings, shape ``(n, d)``, float32, L2-normalized.
    favorite : np.ndarray
        Boolean labels.
    feed_favorite : np.ndarray
        Boolean labels: the favorites that the user made in the feed.
    missing : np.ndarray
        Fileids of the year without a preview or features.
    missing_favorites : np.ndarray
        The favorites among ``missing``, without the feed favorites.
    """

    year: int
    meta: pd.DataFrame
    emb: np.ndarray
    favorite: np.ndarray
    feed_favorite: np.ndarray
    missing: np.ndarray
    missing_favorites: np.ndarray

    @property
    def fileid(self) -> np.ndarray:
        """Fileids in row order."""
        return self.meta["fileid"].to_numpy()
