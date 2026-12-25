# %% Description
"""Feed: the results of the scopes of one user, each with three views.

``scopes.yaml`` in the state directory holds the settings of one user. Its
keys ``scopes`` and ``people`` are optional and fall back to the template
of the image.

A scope is one entry of ``scopes``: a name, a grouping ``by``, a minimum of
photos ``min_photos`` and the ``share`` of its picks. The grouping ``year``
makes one result per year, ``trip`` one per trip and ``place`` one per place
and year for the photos outside trips (see :mod:`photosieve.trips`). The
grouping ``people`` makes one per group of ``people``: the photos of all
years that show each person of the group. A trip can span years. A part
with fewer photos than ``min_photos`` makes no result.

Each result has three views of the same scores. ``delete`` holds the own
photos of each burst except its top own photo, worst first, without
favorites and without photos that have more pixels than that top photo or
an unknown size. Each of them names that top own photo as its keeper. A
photo that another user shares is never a delete candidate and never
keeps an own photo out of the view. A burst is the part of a moment
inside one motive. ``picks`` and ``best`` come from the pool of the part:
its photos that are no delete candidates, and the keepers of its
candidates, also when a keeper lies outside the part. ``best`` holds the
top photo of each motive among the top photos of its bursts. ``picks``
holds ``share`` percent of ``best``, at least ``MIN_PICKS`` and at most
``K_MAX`` photos, in time order: the favorites first, then for a trip the
best photo of each day, then the best of the rest. For people the years
take turns, each with its favorites first. A favorite is the top photo
of its motive or burst. Else the highest score is the top of a
motive. The highest quality score is the top of a burst, also when the taste
score orders the rest, until the burst measure of the taste check passes
(see :mod:`photosieve.metrics`).

A smaller own copy of another own photo (see :mod:`photosieve.copies`,
``copies.cos`` of ``params/feed.yaml``) is never a top or a pick. It is
a delete candidate, also in another burst, unless it is a favorite. Its
keeper is the larger copy, or the keeper of the larger copy when that is
a candidate too. The run finds the candidates and keepers once per year,
and each result shows those of its part. So one photo has one verdict in
all results, and ``picks`` and ``best`` never hold a delete candidate. The
one exception is people: a candidate stands in for a keeper that does not
show the group.

All years of a user get the same kind of score: the taste score when the
driver has a model, else the quality score.
"""

# %% Imports
import hashlib
import json
import re
from dataclasses import dataclass, replace
from datetime import date

import numpy as np
import pandas as pd

from photosieve.copies import copies
from photosieve.data import YearData
from photosieve.models import MomentRule, moments
from photosieve.motives import motives
from photosieve.trips import events

# %% Globals
FIELDS = ("name", "by", "min_photos", "share")
MAX_YEARS = 100
BYS = ("year", "trip", "place", "people")
VIEWS = ("picks", "best", "delete")
MAX_SCOPES = 50
MAX_GROUPS = 100
MAX_NAME = 32
NAME = re.compile(r"[a-z0-9_-]+")
FACE_BONUS = 0.1
MIN_PICKS = 10
K_MAX = 500
OPEN_DAYS = 3
PHOTO_COLUMNS = (
    "result",
    "view",
    "rank",
    "fileid",
    "score",
    "keeper",
    "etag",
    "keeper_etag",
    "taken",
)
PHOTO_TYPES = (
    "str",
    "str",
    "int64",
    "int64",
    "float64",
    "int64",
    "str",
    "str",
    "str",
)


# %% Classes
@dataclass(frozen=True)
class Scope:
    """One entry of ``scopes`` in ``scopes.yaml``.

    Attributes
    ----------
    name : str
        Name of the scope, the first part of each result id.
    by : str
        ``year``, ``trip``, ``place`` or ``people``.
    min_photos : int
        Minimum of photos of a part that makes a result.
    share : int
        Picks per result in percent of its motives.
    people : tuple[tuple[str, ...], ...]
        The groups of the user for ``people``, else empty. A group holds the
        names of the people that must all be in a photo.
    """

    name: str
    by: str
    min_photos: int
    share: int
    people: tuple[tuple[str, ...], ...] = ()


@dataclass(frozen=True)
class Structure:
    """The scores and the groups of one year, or of all years after :func:`join`.

    Attributes
    ----------
    target : YearData
        The photos.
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
    where : pd.DataFrame
        Trip, town and trip name per row (see
        :func:`photosieve.trips.locate`).
    day : np.ndarray
        Local date per row, ``YYYY-MM-DD``.
    keeper : np.ndarray
        Row of the keeper per row: the top own photo of the burst or the
        larger copy for a delete candidate, else -1.
    """

    target: YearData
    score: np.ndarray
    kind: str
    quality: np.ndarray
    inner: np.ndarray
    motive: np.ndarray
    burst: np.ndarray
    where: pd.DataFrame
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
        raise ValueError(f"by of scope {name} must be year, trip, place or people")
    minimum = entry["min_photos"]
    if type(minimum) is not int or minimum < 1:
        raise ValueError(f"min_photos of scope {name} must be 1 or more")
    share = entry["share"]
    if type(share) is not int or not 1 <= share <= 100:
        raise ValueError(f"share of scope {name} must be in 1..100")
    return Scope(name, entry["by"], minimum, share)


def _people(block: object) -> tuple[tuple[str, ...], ...]:
    if not isinstance(block, list) or len(block) > MAX_GROUPS:
        raise ValueError(f"people must be a list of at most {MAX_GROUPS} groups")
    for group in block:
        if (
            not isinstance(group, list)
            or not group
            or any(not isinstance(name, str) or not name for name in group)
            or len(set(group)) != len(group)
        ):
            raise ValueError("a group of people must be a list of different names")
    if len({frozenset(group) for group in block}) != len(block):
        raise ValueError("two groups hold the same people")
    return tuple(tuple(group) for group in block)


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
    own = np.flatnonzero(target.meta["own"].to_numpy(bool))
    found = copies(target.meta.iloc[own], target.emb[own], cos)
    take = (found >= 0) & ~target.favorite[own]
    copy_of = np.full(len(target.fileid), -1, np.int64)
    copy_of[own[take]] = own[found[take]]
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


def _picks(best: np.ndarray, s: Structure, scope: Scope) -> np.ndarray:
    share = -(-scope.share * len(best) // 100)
    liked = s.target.favorite[best]
    ranked = best[np.lexsort((s.target.fileid[best], -s.score[best], ~liked))]
    if scope.by == "trip":
        first = ~pd.Series(s.day[ranked]).duplicated().to_numpy()
        ranked = ranked[np.lexsort((~first, ~s.target.favorite[ranked]))]
    if scope.by == "people":
        year = pd.Series(s.day[ranked]).str[:4]
        turn = year.groupby(year).cumcount().to_numpy()
        ranked = ranked[np.argsort(turn, kind="stable")]
    return np.sort(ranked[: min(max(share, MIN_PICKS), K_MAX)])


def _groups(s: Structure, scope: Scope) -> list[tuple[str, np.ndarray, dict]]:
    inside = [frozenset(json.loads(names)) for names in s.target.meta["people"]]
    found = []
    for group in scope.people:
        mask = np.array([names.issuperset(group) for names in inside], dtype=bool)
        if mask.sum() >= scope.min_photos:
            key = _digest(json.dumps(sorted(group)))
            found.append((key, mask, {"people": ", ".join(group)}))
    return found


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
        The parsed YAML: ``scopes`` and the optional ``people``.

    Returns
    -------
    list[Scope]
        The scopes in the order of the file.

    Raises
    ------
    ValueError
        If the content is no mapping of these keys, a list is too long,
        ``scopes`` is empty, an entry is malformed, two entries are equal by
        their name or their people, or no scope takes the people.
    """
    if not isinstance(content, dict) or content.keys() - {"people"} != {"scopes"}:
        raise ValueError("scopes.yaml takes only the keys scopes and people")
    block = content["scopes"]
    if not isinstance(block, list) or not 1 <= len(block) <= MAX_SCOPES:
        raise ValueError(f"scopes must be a list of 1 to {MAX_SCOPES} entries")
    people = _people(content.get("people", []))
    found = [_entry(entry) for entry in block]
    if people and all(scope.by != "people" for scope in found):
        raise ValueError("people needs a scope by people")
    found = [replace(s, people=people) if s.by == "people" else s for s in found]
    check_unique([scope.name for scope in found], "scope")
    return found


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
    where: pd.DataFrame,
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
    where : pd.DataFrame
        Output of :func:`photosieve.trips.locate` with each photo of the year.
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
        The scores, motives, bursts, trips, places and days of the year.
    """
    meta, emb = target.meta, target.emb
    moment = moments(meta, emb, MomentRule(**feed["burst"]))
    where = where.loc[target.fileid]
    day = meta["datetaken"].dt.strftime("%Y-%m-%d").to_numpy()
    tau, copy = float(feed["motives"]["tau"]), float(feed["motives"]["copy"])
    event = events(where["trip"].to_numpy(), day)
    motive = motives(target.fileid, emb, event, tau, copy)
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
        where,
        day,
        _keepers(target, burst, inner, copy_of),
    )


def join(years: list[Structure]) -> Structure:
    """Join the structures of some years into one.

    Each photo keeps the motive, the burst and the keeper of its year.

    Parameters
    ----------
    years : list[Structure]
        At least one structure, all of the same ``kind``.

    Returns
    -------
    Structure
        The rows of all years in the order of the list. ``target.year`` is
        the year of the first one.
    """

    def rows(values: list) -> np.ndarray:
        return np.concatenate(values)

    sizes = [len(s.score) for s in years]
    first = np.cumsum([0, *sizes[:-1]])
    bursts = np.cumsum([0, *(s.burst.max(initial=-1) + 1 for s in years[:-1])])
    pairs = list(zip(years, first, bursts, strict=True))
    targets = [s.target for s in years]
    arrays = ("emb", "favorite", "feed_favorite", "missing", "missing_favorites")
    target = replace(
        targets[0],
        meta=pd.concat([t.meta for t in targets], ignore_index=True),
        **{name: rows([getattr(t, name) for t in targets]) for name in arrays},
    )
    return Structure(
        target=target,
        score=rows([s.score for s in years]),
        kind=years[0].kind,
        quality=rows([s.quality for s in years]),
        inner=rows([s.inner for s in years]),
        motive=rows([s.motive for s in years]),
        burst=rows([s.burst + offset for s, _, offset in pairs]),
        where=pd.concat([s.where for s in years]),
        day=rows([s.day for s in years]),
        keeper=rows([np.where(s.keeper < 0, -1, s.keeper + n) for s, n, _ in pairs]),
    )


def parts(s: Structure, scope: Scope) -> list[tuple[str, np.ndarray, dict]]:
    """Split the photos into the parts of a scope.

    Parameters
    ----------
    s : Structure
        The photos of one or more years.
    scope : Scope
        The scope.

    Returns
    -------
    list[tuple[str, np.ndarray, dict]]
        Per part with at least ``min_photos`` photos: its key, its row mask
        and its extra fields (``place`` for trips and places, ``people`` for
        people), in the order of the keys or of the groups. The key of a place
        holds its year and a hash of its town, the key of a group a hash of
        its names.
    """
    if scope.by == "people":
        return _groups(s, scope)
    year = pd.Series(s.day).str[:4]
    trip, town, name = (s.where[c].reset_index(drop=True) for c in s.where)
    if scope.by == "year":
        key, place = year, None
    elif scope.by == "trip":
        key, place = trip, name
    else:
        digest = {t: _digest(t) for t in town.unique()}
        key, place = (year + "-" + town.map(digest)).where(town != "", ""), town
    found = []
    for part in sorted(set(key) - {""}):
        mask = (key == part).to_numpy()
        if mask.sum() >= scope.min_photos:
            extra = {} if place is None else {"place": place[mask].iloc[0]}
            found.append((part, mask, extra))
    return found


def views(s: Structure, mask: np.ndarray, scope: Scope) -> dict[str, np.ndarray]:
    """Compute the 3 views of one part.

    Parameters
    ----------
    s : Structure
        The photos of one or more years.
    mask : np.ndarray
        Row mask of the part.
    scope : Scope
        The scope, for the share of the picks.

    Returns
    -------
    dict[str, np.ndarray]
        Fileids per view in the order to show: ``picks`` in time order,
        ``best`` best first, ``delete`` worst first. ``keeper`` holds, for
        each photo of ``delete``, the top own photo of its burst or its
        larger copy. ``picks`` and ``best`` can hold a keeper that lies
        outside the part. For people each photo shows the group, also when a
        better shot does not, and ``delete`` is empty: the other results show
        these photos.
    """
    fileid = s.target.fileid
    delete = _by_score(np.flatnonzero(mask & (s.keeper >= 0)), s, worst_first=True)
    stands_in = s.keeper[delete]
    if scope.by == "people":
        stands_in = delete[~mask[stands_in]]
        delete = delete[:0]
    pool = np.union1d(np.flatnonzero(mask & (s.keeper < 0)), stands_in)
    tops = _top(pool, s.burst, s.target, s.inner)
    best = _top(tops, s.motive, s.target, s.score)
    return {
        "picks": fileid[_picks(best, s, scope)],
        "best": fileid[_by_score(best, s, worst_first=False)],
        "delete": fileid[delete],
        "keeper": fileid[s.keeper[delete]],
    }


def is_open(result: dict, today: date) -> bool:
    """Tell whether a later run can still add photos to a result.

    A year and a place stay open until the year ends. A trip stays open until
    ``OPEN_DAYS`` days after its last day. People stay open.

    Parameters
    ----------
    result : dict
        A result of :func:`make_results`.
    today : date
        The date of the run.

    Returns
    -------
    bool
        True while the period of the result has not ended.
    """
    if result["by"] == "people":
        return True
    if result["by"] == "trip":
        return (today - date.fromisoformat(result["end"])).days <= OPEN_DAYS
    return today.year <= int(result["year"])


def make_results(s: Structure, scopes: list[Scope]) -> tuple[list[dict], pd.DataFrame]:
    """Make the results of all scopes.

    Parameters
    ----------
    s : Structure
        The photos of one or more years.
    scopes : list[Scope]
        The scopes of the user.

    Returns
    -------
    tuple[list[dict], pd.DataFrame]
        One entry per result, whose ``year`` is the year of its last day, and
        one row per photo of a view with the columns ``PHOTO_COLUMNS``. A row
        of ``delete`` holds the etags of the photo and of its keeper; the
        other rows hold empty text there. Each row holds the local time of
        its photo in ``taken``.
    """
    score_of = pd.Series(s.score, index=s.target.fileid)
    meta = s.target.meta.set_index("fileid")
    etag_of = meta["etag"]
    taken_of = meta["datetaken"].dt.strftime("%Y-%m-%d %H:%M:%S")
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
                    "year": int(days.max()[:4]),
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
                        "taken": taken_of.loc[ids].to_numpy(),
                    }
                )
                if name == "delete":
                    table["keeper"] = found["keeper"]
                    table["etag"] = etag_of.loc[ids].to_numpy()
                    table["keeper_etag"] = etag_of.loc[found["keeper"]].to_numpy()
                tables.append(table)
    return results, photo_table(tables)
