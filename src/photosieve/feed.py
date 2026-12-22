# %% Description
"""Feed: the results of the scopes of one user, each with three views.

``scopes.yaml`` in the state directory holds the scopes of one user. Its
one key ``scopes`` is optional and falls back to the template of the
image.

A scope is one entry of ``scopes``: a name, a grouping
``by``, a minimum of photos ``min_photos`` and the ``size`` and
``spread`` of its picks. The grouping ``year`` makes one result per year,
``trip`` one per trip, ``month`` one per month and ``place`` one per place
of each year. A part with fewer photos than ``min_photos`` makes no result.

Each result has three views of the same scores. ``delete`` holds the own
photos of each burst except its top own photo, worst first, without
favorites and without photos that have more pixels than that top photo or
an unknown size. Each of them names that top own photo as its keeper. A
photo that another user shares is never a delete candidate and never
keeps an own photo out of the view. A burst is the part of a moment
inside one motive. ``picks`` and ``best`` come from the pool of the part:
its photos that are no delete candidates, and the keepers of its
candidates, also when a keeper lies outside the part. ``picks`` holds the
favorites of the pool, then the best photo of one motive after the other,
up to the size. A pool with more favorites than the size gives favorites
only. The spread ``days`` gives each day an equal share of the size.
``best`` holds the top photo of each motive among the top photos of its
bursts. A favorite is the top photo of its motive or burst. Else the
highest score is the top of a motive. The highest quality score is the
top of a burst, also when the taste score orders the rest, until the
burst measure of the taste check passes (see :mod:`photosieve.metrics`).

A smaller own copy of another own photo (see :mod:`photosieve.copies`,
``copies.cos`` of ``params/feed.yaml``) is never a top or a pick. It is
a delete candidate, also in another burst, unless it is a favorite. Its
keeper is the larger copy, or the keeper of the larger copy when that is
a candidate too. The run finds the candidates and keepers once per year,
and each result shows those of its part. So one photo has one verdict in
all results, and ``picks`` and ``best`` never hold a delete candidate.

All years of a user get the same kind of score: the taste score when the
driver has a model, else the quality score.
"""

# %% Imports
import hashlib
import re
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from photosieve.copies import copies
from photosieve.data import YearData
from photosieve.models import K_MAX, MomentRule, moments, select, select_events
from photosieve.motives import motives
from photosieve.trips import TripRule, day_of, detect, events, trip_of

# %% Globals
FIELDS = ("name", "by", "min_photos", "size", "spread")
USER_KEYS = ("scopes",)
MAX_YEARS = 100
BYS = ("year", "trip", "month", "place")
SPREADS = ("top", "days")
VIEWS = ("picks", "best", "delete")
MAX_SCOPES = 50
MAX_NAME = 32
NAME = re.compile(r"[a-z0-9_-]+")
FACE_BONUS = 0.1
PHOTO_COLUMNS = (
    "result",
    "view",
    "rank",
    "fileid",
    "score",
    "keeper",
    "etag",
    "keeper_etag",
)
PHOTO_TYPES = ("str", "str", "int64", "int64", "float64", "int64", "str", "str")


# %% Classes
@dataclass(frozen=True)
class Scope:
    """One entry of ``scopes`` in ``scopes.yaml``.

    Attributes
    ----------
    name : str
        Name of the scope, the first part of each result id.
    by : str
        ``year``, ``trip``, ``month`` or ``place``.
    min_photos : int
        Minimum of photos of a part that makes a result.
    size : int
        Number of picks per result, favorites included.
    spread : str
        ``top`` for the best motives, ``days`` for an equal share per day.
    """

    name: str
    by: str
    min_photos: int
    size: int
    spread: str


@dataclass(frozen=True)
class User:
    """The content of ``scopes.yaml``, with the template for missing scopes.

    Attributes
    ----------
    scopes : list[Scope]
        The scopes of the user, else those of the template.
    """

    scopes: list[Scope]


@dataclass(frozen=True)
class Structure:
    """The scores and the groups of one year.

    Attributes
    ----------
    target : YearData
        The year.
    score : np.ndarray
        Score per row, higher is better.
    kind : str
        ``taste`` or ``quality``.
    quality : np.ndarray
        Quality score per row.
    inner : np.ndarray
        The score that picks the top photo of a burst: ``quality``, or
        ``score`` when the burst measure of the taste check passed.
    motive : np.ndarray
        Motive label per row.
    burst : np.ndarray
        Burst label per row: one label per moment and motive.
    trips : pd.DataFrame
        The trips of the year (see :func:`photosieve.trips.detect`), found
        from the own photos: a shared photo moves neither home nor a trip.
    trip : np.ndarray
        Trip index per row, -1 outside trips. A shared photo joins the trip
        of its date.
    day : np.ndarray
        Local date per row, ``YYYY-MM-DD``.
    keeper : np.ndarray
        Row of the keeper per row: the top own photo of the burst for a
        delete candidate, else -1.
    """

    target: YearData
    score: np.ndarray
    kind: str
    quality: np.ndarray
    inner: np.ndarray
    motive: np.ndarray
    burst: np.ndarray
    trips: pd.DataFrame
    trip: np.ndarray
    day: np.ndarray
    keeper: np.ndarray


# %% Private helpers
def _entry(entry: object) -> Scope:
    name = check_entry(entry, FIELDS, "scope")
    if len(name) > MAX_NAME:
        raise ValueError(
            f"name of scope {name} must have at most {MAX_NAME} characters"
        )
    if entry["by"] not in BYS:
        raise ValueError(f"by of scope {name} must be year, trip, month or place")
    minimum = entry["min_photos"]
    if type(minimum) is not int or minimum < 1:
        raise ValueError(f"min_photos of scope {name} must be 1 or more")
    size = entry["size"]
    if type(size) is not int or not 1 <= size <= K_MAX:
        raise ValueError(f"size of scope {name} must be in 1..{K_MAX}")
    if entry["spread"] not in SPREADS:
        raise ValueError(f"spread of scope {name} must be top or days")
    return Scope(name, entry["by"], minimum, size, entry["spread"])


def read_years(value: object, key: str) -> list[int]:
    """Check a list of years and return it sorted.

    Parameters
    ----------
    value : object
        The value of ``key``.
    key : str
        The name of the value, for the error.

    Returns
    -------
    list[int]
        The years, sorted; empty for an empty list.

    Raises
    ------
    ValueError
        If the value is no list of at most ``MAX_YEARS`` unique 4-digit
        years.
    """
    if (
        not isinstance(value, list)
        or len(value) > MAX_YEARS
        or any(type(y) is not int or not 1000 <= y <= 9999 for y in value)
        or len(set(value)) != len(value)
    ):
        raise ValueError(
            f"{key} must be a list of at most {MAX_YEARS} unique 4-digit years"
        )
    return sorted(value)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _labels(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    if len(first) == 0:
        return np.zeros(0, dtype=np.int64)
    pairs = pd.MultiIndex.from_arrays([first, second])
    return pd.factorize(pairs)[0].astype(np.int64)


def _top(
    rows: np.ndarray, group: np.ndarray, target: YearData, score: np.ndarray
) -> np.ndarray:
    fileid, favorite = target.fileid, target.favorite
    order = rows[np.lexsort((fileid[rows], -score[rows], ~favorite[rows], group[rows]))]
    first = np.r_[True, group[order][1:] != group[order][:-1]]
    return order[first[: len(order)]]


def _copy_of(target: YearData, cos: float) -> np.ndarray:
    rows = np.arange(len(target.fileid))
    own = rows[target.meta["own"].to_numpy(bool)]
    found = copies(target.meta.iloc[own], target.emb[own], cos)
    found = found[found["keeper"] == 0]
    row = pd.Series(rows, index=target.fileid)
    member = row.loc[found["fileid"]].to_numpy()
    larger = row.loc[found["group"]].to_numpy()
    take = ~target.favorite[member]
    copy_of = np.full(len(rows), -1, np.int64)
    copy_of[member[take]] = larger[take]
    return copy_of


def _keepers(
    target: YearData, burst: np.ndarray, inner: np.ndarray, copy_of: np.ndarray
) -> np.ndarray:
    meta = target.meta
    mine = np.flatnonzero((copy_of < 0) & meta["own"].to_numpy(bool))
    tops = _top(mine, burst, target, inner)
    rest = np.setdiff1d(mine, tops)
    rest = rest[~target.favorite[rest]]
    keeper = np.full(len(target.fileid), -1, np.int64)
    keeper[rest] = pd.Series(tops, index=burst[tops]).loc[burst[rest]].to_numpy()
    pixels = meta["w"].to_numpy(np.int64) * meta["h"].to_numpy(np.int64)
    stays = (pixels[rest] == 0) | (pixels[rest] > pixels[keeper[rest]])
    keeper[rest[stays]] = -1
    small = np.flatnonzero(copy_of >= 0)
    larger = copy_of[small]
    keeper[small] = np.where(keeper[larger] >= 0, keeper[larger], larger)
    return keeper


def _by_score(rows: np.ndarray, s: Structure, worst_first: bool) -> np.ndarray:
    sign = 1.0 if worst_first else -1.0
    return rows[np.lexsort((s.target.fileid[rows], sign * s.score[rows]))]


def _picks(rows: np.ndarray, s: Structure, scope: Scope) -> np.ndarray:
    fileid, favorite = s.target.fileid, s.target.favorite
    k = scope.size
    liked = rows[favorite[rows]]
    over = len(liked) > k
    if over:
        rows = liked
    keep = np.zeros(0, np.int64) if over else fileid[liked]
    if scope.spread == "top":
        return select(fileid[rows], s.score[rows], s.motive[rows], k, True, keep)
    _, day = np.unique(s.day[rows], return_inverse=True)
    return select_events(fileid[rows], s.score[rows], s.motive[rows], day, k, 0.0, keep)


# %% Public functions
def check_entry(entry: object, fields: tuple[str, ...], kind: str) -> str:
    """Check the keys and the name of one entry of a list.

    Parameters
    ----------
    entry : object
        The parsed entry.
    fields : tuple[str, ...]
        The keys that the entry must have, no more.
    kind : str
        The word for the entry in the errors, such as ``scope``.

    Returns
    -------
    str
        The name of the entry.

    Raises
    ------
    ValueError
        If the entry is no mapping with exactly ``fields``, or its name is no
        text that matches ``NAME``.
    """
    keys = sorted(map(str, entry)) if isinstance(entry, dict) else []
    if keys != sorted(fields):
        name = entry.get("name") if isinstance(entry, dict) else None
        raise ValueError(
            f"{kind} {name!r} needs exactly the keys {', '.join(fields)}; "
            f"it has {', '.join(keys) or 'none'}"
        )
    name = entry["name"]
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ValueError(f"bad {kind} name {name!r}")
    return name


def check_unique(names: list[str], kind: str) -> None:
    """Check that no two entries of a list share a name.

    Parameters
    ----------
    names : list[str]
        The names in the order of the list.
    kind : str
        The word for the entries in the error, such as ``scope``.

    Raises
    ------
    ValueError
        If a name is there twice.
    """
    twice = sorted({n for n in names if names.count(n) > 1})
    if twice:
        raise ValueError(f"two {kind}s have the name {twice[0]!r}")


def read_scopes(content: object) -> list[Scope]:
    """Check the content of ``scopes.yaml`` and return its scopes.

    Parameters
    ----------
    content : object
        The parsed YAML.

    Returns
    -------
    list[Scope]
        The scopes in the order of the file.

    Raises
    ------
    ValueError
        If the content is no mapping with the one key ``scopes``, the list
        is empty or too long, an entry is malformed, or two entries share a
        name.
    """
    if not isinstance(content, dict) or sorted(map(str, content)) != ["scopes"]:
        raise ValueError("scopes.yaml must hold exactly the key scopes")
    block = content["scopes"]
    if not isinstance(block, list) or not 1 <= len(block) <= MAX_SCOPES:
        raise ValueError(f"scopes must be a list of 1 to {MAX_SCOPES} entries")
    found = [_entry(entry) for entry in block]
    check_unique([scope.name for scope in found], "scope")
    return found


def read_user(content: object, template: object) -> User:
    """Check the content of ``scopes.yaml`` of a user.

    Parameters
    ----------
    content : object
        The parsed YAML, or ``None`` when the state has no ``scopes.yaml``.
    template : object
        The parsed template of the image, used when ``scopes`` is missing.

    Returns
    -------
    User
        The scopes of the user.

    Raises
    ------
    ValueError
        If the content is no mapping, holds another key, or its scopes
        break the rules of :func:`read_scopes`.
    """
    if content is None:
        return User(read_scopes(template))
    if not isinstance(content, dict) or not set(content) <= set(USER_KEYS):
        raise ValueError(
            "scopes.yaml must be a mapping with no other keys than "
            + ", ".join(USER_KEYS)
        )
    return User(
        read_scopes({"scopes": content["scopes"]} if "scopes" in content else template)
    )


def photo_table(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Join the photo rows of results into one table with fixed types.

    Parameters
    ----------
    tables : list[pd.DataFrame]
        Tables with the columns ``PHOTO_COLUMNS``; empty ones are left out.

    Returns
    -------
    pd.DataFrame
        The rows of all tables, or no row, with the types ``PHOTO_TYPES``.
    """
    full = [table for table in tables if len(table)]
    if not full:
        pairs = zip(PHOTO_COLUMNS, PHOTO_TYPES, strict=True)
        return pd.DataFrame({c: pd.Series(dtype=t) for c, t in pairs})
    return pd.concat(full, ignore_index=True)[list(PHOTO_COLUMNS)]


def quality_score(meta: pd.DataFrame) -> np.ndarray:
    """Score photos by their quality, without taste.

    The score is the mean of 2 terms in [0, 1]: the rank of the sharpness
    within the rows, and 1 minus the larger share of almost black or almost
    white pixels. A photo with a face gets ``FACE_BONUS`` on top, so a face
    decides only between photos of about the same quality. The feed and the
    baseline ``quality`` of the taste check use this score.

    Parameters
    ----------
    meta : pd.DataFrame
        Metadata and quality of one year.

    Returns
    -------
    np.ndarray
        Score per row, higher is better.
    """
    if len(meta) == 0:
        return np.zeros(0)
    sharp = meta["sharpness"].rank(pct=True).to_numpy(np.float64)
    dark = meta["dark"].to_numpy(np.float64)
    bright = meta["bright"].to_numpy(np.float64)
    exposure = 1.0 - np.maximum(dark, bright)
    face = (meta["faces"].to_numpy(np.float64) > 0).astype(np.float64)
    return np.nan_to_num((sharp + exposure) / 2.0 + FACE_BONUS * face)


def structure(
    target: YearData,
    score: np.ndarray,
    kind: str,
    rule: TripRule,
    feed: dict,
    taste_bursts: bool = False,
) -> Structure:
    """Build the groups of one year for its results.

    Parameters
    ----------
    target : YearData
        The year, rows sorted by ``epoch``.
    score : np.ndarray
        Score per row.
    kind : str
        ``taste`` or ``quality``.
    rule : TripRule
        The trip rule with the home of the year (see
        :func:`photosieve.trips.year_rule`).
    feed : dict
        Content of ``params/feed.yaml``: ``burst`` (a moment rule),
        ``motives`` (``tau`` and ``copy``) and ``copies`` (``cos``, see
        :mod:`photosieve.copies`).
    taste_bursts : bool, optional
        Let ``score`` pick the top photo of each burst instead of the
        quality score. By default the quality score picks it.

    Returns
    -------
    Structure
        The scores, motives, bursts, trips and days of the year.
    """
    meta, emb = target.meta, target.emb
    moment = moments(meta, emb, MomentRule(**feed["burst"]))
    found = detect(meta[meta["own"].to_numpy(bool)], rule)
    tau, copy = float(feed["motives"]["tau"]), float(feed["motives"]["copy"])
    motive = motives(target.fileid, emb, events(meta, found), tau, copy)
    quality = quality_score(meta)
    burst = _labels(motive, moment)
    copy_of = _copy_of(target, float(feed["copies"]["cos"]))
    inner = score if taste_bursts else quality
    return Structure(
        target,
        score,
        kind,
        quality,
        inner,
        motive,
        burst,
        found,
        trip_of(meta, found),
        day_of(meta),
        _keepers(target, burst, inner, copy_of),
    )


def parts(s: Structure, scope: Scope) -> list[tuple[str, np.ndarray, dict]]:
    """Split one year into the parts of a scope.

    Parameters
    ----------
    s : Structure
        The year.
    scope : Scope
        The scope.

    Returns
    -------
    list[tuple[str, np.ndarray, dict]]
        Per part with at least ``min_photos`` photos: its key, its row mask
        and its extra fields (``place`` for trips and places).
    """
    year, n = s.target.year, len(s.target.fileid)
    if scope.by == "year":
        found = [(str(year), np.ones(n, dtype=bool), {})]
    elif scope.by == "trip":
        found = [
            (str(row.start)[:10], s.trip == i, {"place": str(row.place)})
            for i, row in enumerate(s.trips.itertuples(index=False))
        ]
    elif scope.by == "month":
        month = np.asarray([day[:7] for day in s.day], dtype=str)
        found = [(m, month == m, {}) for m in np.unique(month)]
    else:
        place = s.target.meta["place"].fillna("").astype(str).to_numpy()
        found = [
            (f"{year}-{_digest(p)}", place == p, {"place": p})
            for p in sorted(set(place) - {""})
        ]
    return [part for part in found if int(part[1].sum()) >= scope.min_photos]


def views(s: Structure, mask: np.ndarray, scope: Scope) -> dict[str, np.ndarray]:
    """Compute the 3 views of one part.

    Parameters
    ----------
    s : Structure
        The year.
    mask : np.ndarray
        Row mask of the part.
    scope : Scope
        The scope, for the size and the spread of the picks.

    Returns
    -------
    dict[str, np.ndarray]
        Fileids per view in the order to show: ``picks`` favorites first,
        ``best`` best first, ``delete`` worst first. ``keeper`` holds, for
        each photo of ``delete``, the top own photo of its burst. ``picks``
        and ``best`` can hold a keeper that lies outside the part.
    """
    fileid = s.target.fileid
    delete = _by_score(np.flatnonzero(mask & (s.keeper >= 0)), s, worst_first=True)
    pool = np.union1d(np.flatnonzero(mask & (s.keeper < 0)), s.keeper[delete])
    tops = _top(pool, s.burst, s.target, s.inner)
    best = _top(tops, s.motive, s.target, s.score)
    return {
        "picks": _picks(pool, s, scope),
        "best": fileid[_by_score(best, s, worst_first=False)],
        "delete": fileid[delete],
        "keeper": fileid[s.keeper[delete]],
    }


def is_open(result: dict, today: date, gap: int) -> bool:
    """Tell whether a later run can still add photos to a result.

    A year and a place stay open until the year ends, a month until the
    month ends. A trip stays open while an away day can still extend it:
    until ``gap + 1`` days after its last day (see ``max_gap_days``).

    Parameters
    ----------
    result : dict
        A result of :func:`year_results`.
    today : date
        The date of the run.
    gap : int
        The ``max_gap_days`` of the trip rule.

    Returns
    -------
    bool
        True while the period of the result has not ended.
    """
    if result["by"] == "trip":
        return (today - date.fromisoformat(result["end"])).days <= gap + 1
    if result["by"] == "month":
        return today.isoformat()[:7] <= result["key"]
    return today.year <= int(result["year"])


def year_results(s: Structure, scopes: list[Scope]) -> tuple[list[dict], pd.DataFrame]:
    """Make the results of all scopes in one year.

    Parameters
    ----------
    s : Structure
        The year.
    scopes : list[Scope]
        The scopes of the user.

    Returns
    -------
    tuple[list[dict], pd.DataFrame]
        One entry per result, and one row per photo of a view with the
        columns ``PHOTO_COLUMNS``. A row of ``delete`` holds the etags of the
        photo and of its keeper; the other rows hold empty text there.
    """
    score_of = pd.Series(s.score, index=s.target.fileid)
    etag_of = s.target.meta.set_index("fileid")["etag"]
    favorite = s.target.favorite
    results, tables = [], []
    for scope in scopes:
        for key, mask, extra in parts(s, scope):
            rid = f"{scope.name}:{key}"
            found = views(s, mask, scope)
            days = s.day[mask]
            results.append(
                {
                    "id": rid,
                    "scope": scope.name,
                    "by": scope.by,
                    "year": s.target.year,
                    "key": key,
                    "start": str(days.min()),
                    "end": str(days.max()),
                    "photos": int(mask.sum()),
                    "favorites": int((mask & favorite).sum()),
                    "score": s.kind,
                    "views": {name: len(found[name]) for name in VIEWS},
                    **extra,
                }
            )
            for name in VIEWS:
                ids = found[name]
                table = pd.DataFrame(
                    {
                        "result": rid,
                        "view": name,
                        "rank": np.arange(1, len(ids) + 1),
                        "fileid": ids,
                        "score": score_of.loc[ids].to_numpy().round(4),
                        "keeper": 0,
                        "etag": "",
                        "keeper_etag": "",
                    }
                )
                if name == "delete":
                    table["keeper"] = found["keeper"]
                    table["etag"] = etag_of.loc[ids].to_numpy()
                    table["keeper_etag"] = etag_of.loc[found["keeper"]].to_numpy()
                tables.append(table)
    return results, photo_table(tables)
