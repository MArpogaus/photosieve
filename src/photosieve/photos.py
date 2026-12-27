# %% Description
"""Photos: the table of the photos and their pixels.

A folder or a table with a header names the photos. Only ``path`` must be
there. A photo without a capture time takes its ``day`` from its file name.
"""

# %% Imports
import csv
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from PIL import ExifTags, Image, ImageOps

# %% Globals
COLUMNS = [
    "path", "version", "taken", "day", "own", "liked", "lat", "lon", "width", "height"
]  # fmt: skip
DEFAULTS = {
    "id": "",
    "version": "",
    "name": "",
    "taken": "",
    "lat": "",
    "lon": "",
    "width": "",
    "height": "",
    "own": "1",
    "liked": "0",
}
NUMBERS = ("lat", "lon", "width", "height")
FLAGS = {"1": True, "0": False}
NAME_DATE = (
    r"(?<!\d)((?:19|20)\d\d)[-_.]?(0[1-9]|1[0-2])[-_.]?(0[1-9]|[12]\d|3[01])(?!\d)"
)
DEGREES = np.array([1, 1 / 60, 1 / 3600])
LUMA = np.array([0.299, 0.587, 0.114], np.float32)
SIDEWAYS = (5, 6, 7, 8)
FACE = [
    "x", "y", "width", "height", "score", "yaw", "blink", "smile"
]  # fmt: skip
VECTOR = 512


# %% Classes
class Photo(NamedTuple):
    """What a feature reads: the file and its version."""

    id: object
    version: str
    path: str


# %% Private helpers
def _degrees(gps: dict, value: int, ref: int, negative: str) -> str:
    if value not in gps:
        return ""
    sign = -1 if gps.get(ref) == negative else 1
    return str(sign * float(np.dot([float(v) for v in gps[value]], DEGREES)))


def _exif(path: Path) -> dict[str, str]:
    try:
        with Image.open(path) as img:
            return _tags(img.getexif(), img.size)
    except Exception:  # noqa: BLE001
        return {}


def _tags(exif: Image.Exif, size: tuple[int, int]) -> dict[str, str]:
    taken = exif.get_ifd(ExifTags.IFD.Exif).get(ExifTags.Base.DateTimeOriginal, "")
    gps = exif.get_ifd(ExifTags.IFD.GPSInfo)
    tag = ExifTags.GPS
    time = pd.to_datetime(str(taken), format="%Y:%m:%d %H:%M:%S", errors="coerce")
    if exif.get(ExifTags.Base.Orientation) in SIDEWAYS:
        size = size[::-1]
    return {
        "taken": "" if pd.isna(time) else str(time),
        "lat": _degrees(gps, tag.GPSLatitude, tag.GPSLatitudeRef, "S"),
        "lon": _degrees(gps, tag.GPSLongitude, tag.GPSLongitudeRef, "W"),
        "width": str(size[0]),
        "height": str(size[1]),
    }


def _read_folder(folder: Path) -> pd.DataFrame:
    known = Image.registered_extensions()
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in known)
    rows = [
        {
            **DEFAULTS,
            "id": str(p.relative_to(folder)),
            "path": str(p),
            "version": str(p.stat().st_mtime_ns),
            **_exif(p),
        }
        for p in files
    ]
    return pd.DataFrame(rows, columns=["path", *DEFAULTS])


def _read_table(path: Path) -> pd.DataFrame:
    raw = _flat(path)
    if "path" not in raw:
        raise ValueError(f"{path}: the column path is missing")
    raw = raw.assign(**{c: v for c, v in DEFAULTS.items() if c not in raw})
    raw["id"] = raw["id"].where(raw["id"] != "", raw["path"])
    raw["path"] = [str(path.parent / p) if p else "" for p in raw["path"]]
    return raw


def _ids(raw: pd.DataFrame) -> pd.Series:
    ids = raw["id"]
    return ids.astype("int64") if ids.str.fullmatch(r"\d{1,18}").all() else ids


def _flag(column: pd.Series) -> pd.Series:
    if not column.isin(list(FLAGS)).all():
        raise ValueError(f"the column {column.name} must hold 1 or 0")
    return column.map(FLAGS).astype(bool)


def _number(column: pd.Series) -> pd.Series:
    try:
        return pd.to_numeric(column.replace("", None)).astype(float)
    except ValueError as err:
        raise ValueError(f"the column {column.name} must hold numbers: {err}") from err


def _flat(path: Path) -> pd.DataFrame:
    return pd.read_csv(
        path, sep="\t", dtype=str, keep_default_na=False, quoting=csv.QUOTE_NONE
    )


# %% Public functions
def read_photos(source: Path) -> pd.DataFrame:
    """Return one row per photo of a folder or a table, the index is the id.

    The id of a photo in a folder is its path below that folder. A
    relative ``path`` starts at the folder of the table. ``taken`` is the local time
    and ``day`` its date. Without ``taken``, the date in ``name`` gives ``day``.
    Unknown values are missing, and unknown columns stay out.
    """
    raw = _read_folder(source) if source.is_dir() else _read_table(source)
    if raw.empty:
        raise ValueError(f"{source}: no photos")
    if raw["id"].duplicated().any():
        raise ValueError("two photos have the same id")
    name = raw["name"].where(raw["name"] != "", raw["path"].map(lambda p: Path(p).name))
    taken = pd.to_datetime(raw["taken"].replace("", None), format="ISO8601")
    parts = name.str.extract(NAME_DATE)
    named = pd.to_datetime(parts[0] + parts[1] + parts[2], errors="coerce")
    table = raw[["path", "version"]].assign(
        id=_ids(raw),
        taken=taken,
        day=taken.dt.normalize().fillna(named),
        own=_flag(raw["own"]),
        liked=_flag(raw["liked"]),
        **{c: _number(raw[c]) for c in NUMBERS},
    )
    return table.set_index("id").sort_index()


def read_image(path: str, size: int) -> Image.Image:
    """Return the upright RGB picture, decoded near ``size`` pixels or larger."""
    with Image.open(path) as img:
        img.draft("RGB", (size, size))
        return ImageOps.exif_transpose(img).convert("RGB")


def read_gray(path: str, size: int) -> np.ndarray:
    """Return the brightness of the picture, 0 to 1, within ``size`` pixels."""
    img = read_image(path, size)
    img.thumbnail((size, size), Image.Resampling.BILINEAR)
    return np.asarray(img, np.float32) / 255 @ LUMA


def moments(table: pd.DataFrame) -> pd.Series:
    """Return the scene of each photo, or its own id when it has no scene."""
    scene = table["scene"].astype(object)
    return scene.where(scene.notna(), table.index.to_series()).astype(str)


def read_known(path: Path) -> pd.DataFrame:
    """Return the faces with a name: ``id``, a position as shares and ``person``."""
    raw = _flat(path)
    if missing := {"id", *FACE[:4], "person"} - set(raw):
        raise ValueError(f"{path}: these columns are missing: {sorted(missing)}")
    known = raw[["person"]].assign(
        id=_ids(raw), **{c: _number(raw[c]) for c in FACE[:4]}
    )
    if known.isna().any(axis=None) or (known["person"] == "").any():
        raise ValueError(f"{path}: a face has no position or no person")
    return known


def read_faces(faces: pd.Series) -> tuple[pd.DataFrame, np.ndarray]:
    """Return a table with one row per face, and the vectors of the faces.

    ``faces`` holds the value of the feature per photo id. ``id`` names the photo and
    ``face`` counts its faces from 0.
    """
    known = faces.dropna()
    width = len(FACE) + VECTOR
    count = [len(value) // width for value in known]
    values = np.concatenate([np.zeros(0, np.float32), *known]).reshape(-1, width)
    table = pd.DataFrame(values[:, : len(FACE)], columns=FACE)
    table.insert(0, "id", known.index.repeat(count))
    table.insert(1, "face", table.groupby("id").cumcount())
    return table, values[:, len(FACE) :]
