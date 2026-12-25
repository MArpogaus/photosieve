# %% Description
"""Feed: the results of the scopes of one user, each with three views.

A scope groups the photos by year, trip, place or people (see
:mod:`photosieve.scopes`). Each part with enough photos is one result with
the views ``picks`` and ``best``. The result of the scope ``LIBRARY`` holds
all photos and is the only one with the view ``delete``. The run finds the
bursts, the keepers and the delete candidates once per year, so one photo
has one verdict in all results. The rules of the views live in
``docs/design.md``, section 3.3.
"""

# %% Imports
import hashlib
import json
from dataclasses import dataclass, replace
from datetime import date

import numpy as np
import pandas as pd

from photosieve.copies import copies
from photosieve.data import YearData
from photosieve.models import MomentRule, moments
from photosieve.motives import motives
from photosieve.scopes import ROLLING, Scope
from photosieve.trips import events

# %% Globals
VIEWS = ("picks", "best", "delete")
FACE_BONUS = 0.1
MIN_PICKS = 10
K_MAX = 500
OPEN_DAYS = 3
PHOTO_COLUMNS = (
    "result",
    "view",
    "rank",
    "fileid",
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
    "int64",
    "str",
    "str",
    "str",
)


# %% Classes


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


def _ranked(best: np.ndarray, s: Structure, scope: Scope) -> np.ndarray:
    liked = s.target.favorite[best]
    ranked = best[np.lexsort((s.target.fileid[best], -s.score[best], ~liked))]
    if scope.by == "trip":
        first = ~pd.Series(s.day[ranked]).duplicated().to_numpy()
        ranked = ranked[np.lexsort((~first, ~s.target.favorite[ranked]))]
    if scope.by in ROLLING:
        year = pd.Series(s.day[ranked]).str[:4]
        turn = year.groupby(year).cumcount().to_numpy()
        ranked = ranked[np.argsort(turn, kind="stable")]
    return ranked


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


def photo_table(tables: list[pd.DataFrame]) -> pd.DataFrame:
    """Join the photo rows of results into one table with fixed types.

    Empty tables are left out. Without a row the table keeps the types of
    ``PHOTO_TYPES``.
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

    ``feed`` is the content of ``params/feed.yaml``: ``burst`` (a moment
    rule), ``motives`` (``tau`` and ``link``) and ``copies`` (``cos``).
    With ``taste_bursts``, ``score`` picks the top photo of each burst
    instead of the quality score.
    """
    meta, emb = target.meta, target.emb
    moment = moments(meta, emb, MomentRule(**feed["burst"]))
    where = where.loc[target.fileid]
    day = meta["datetaken"].dt.strftime("%Y-%m-%d").to_numpy()
    tau, link = float(feed["motives"]["tau"]), float(feed["motives"]["link"])
    event = events(where["trip"].to_numpy(), day)
    motive = motives(target.fileid, emb, event, tau, link)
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

    Each photo keeps the motive, the burst and the keeper of its year. The
    years must have the same ``kind``. ``target.year`` is the year of the
    first one.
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

    Returns per part with at least ``min_photos`` photos: its key, its row
    mask and its extra fields (``place`` for trips and places, ``people`` for
    people), in the order of the keys or of the groups.
    """
    if scope.by == "people":
        return _groups(s, scope)
    if scope.by == "library":
        whole = np.ones(len(s.day), dtype=bool)
        return [("all", whole, {})] if len(whole) >= scope.min_photos else []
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

    Returns the fileids per view in the order to show: ``picks`` in time
    order, ``best`` best first, ``delete`` worst first. For the library, the
    years take turns in ``best``. ``keeper`` holds, for each photo of
    ``delete``, its keeper. The rules are in ``docs/design.md`` (3.3).
    """
    fileid = s.target.fileid
    delete = _by_score(np.flatnonzero(mask & (s.keeper >= 0)), s, worst_first=True)
    stands_in = s.keeper[delete]
    if scope.by == "people":
        stands_in = delete[~mask[stands_in]]
    pool = np.union1d(np.flatnonzero(mask & (s.keeper < 0)), stands_in)
    tops = _top(pool, s.burst, s.target, s.inner)
    best = _top(tops, s.motive, s.target, s.score)
    ranked = _ranked(best, s, scope)
    share = -(-scope.share * len(best) // 100)
    whole = scope.by == "library"
    return {
        "picks": fileid[np.sort(ranked[: min(max(share, MIN_PICKS), K_MAX)])],
        "best": fileid[ranked if whole else _by_score(best, s, worst_first=False)],
        "delete": fileid[delete],
        "keeper": fileid[s.keeper[delete]],
    }


def is_open(result: dict, today: date) -> bool:
    """Tell whether a later run can still add photos to a result.

    A year and a place stay open until the year ends. A trip stays open until
    ``OPEN_DAYS`` days after its last day. People and the library stay open.
    """
    if result["by"] in ROLLING:
        return True
    if result["by"] == "trip":
        return (today - date.fromisoformat(result["end"])).days <= OPEN_DAYS
    return today.year <= int(result["year"])


def make_results(s: Structure, scopes: list[Scope]) -> tuple[list[dict], pd.DataFrame]:
    """Make the results of all scopes.

    Returns one entry per result, whose ``year`` is the year of its last day,
    and one row per photo of a view with the columns ``PHOTO_COLUMNS``. A row
    of ``delete`` holds the etags of the photo and of its keeper; the other
    rows hold empty text there. ``taken`` holds the local time of the photo.
    """
    meta = s.target.meta.set_index("fileid")
    etag_of = meta["etag"]
    taken_of = meta["datetaken"].dt.strftime("%Y-%m-%d %H:%M:%S")
    favorite = s.target.favorite
    results, tables = [], []
    for scope in scopes:
        names = VIEWS if scope.by == "library" else ("picks", "best")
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
                    "views": {n: len(found[n]) if n in names else 0 for n in VIEWS},
                    **extra,
                }
            )
            for name in names:
                ids = found[name]
                table = pd.DataFrame(
                    {
                        "result": rid,
                        "view": name,
                        "rank": np.arange(1, len(ids) + 1),
                        "fileid": ids,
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
